# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the Ascend 910C direct Key-Pool bridge and metadata builder guards."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention import indexer_kpool
from vllm_ascend.ops import kpool_direct_a3


def test_kpool_direct_overlap_detection_distinguishes_shared_storage_views():
    slab = torch.empty(4096, dtype=torch.float32)
    tail_view = slab[:1024].view(1, 4, 256)
    disjoint_view = slab[1024:2048].view(4, 256)
    overlap_view = slab[512:1536].view(4, 256)

    assert not kpool_direct_a3._byte_spans_overlap(kpool_direct_a3._tensor_byte_span(tail_view), kpool_direct_a3._tensor_byte_span(disjoint_view))
    assert kpool_direct_a3._byte_spans_overlap(kpool_direct_a3._tensor_byte_span(tail_view), kpool_direct_a3._tensor_byte_span(overlap_view))


def test_kpool_direct_is_capturing_fails_closed():
    fake_npu = SimpleNamespace(
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("probe fail")),
    )
    with patch.object(torch, "npu", fake_npu, create=True):
        assert kpool_direct_a3._is_capturing(torch.device("cpu")) is True


def test_kpool_direct_norm_eps_requires_normal_positive_fp32():
    assert kpool_direct_a3._is_valid_fp32_pos(1e-6) is True
    assert kpool_direct_a3._is_valid_fp32_pos(0.0) is False
    assert kpool_direct_a3._is_valid_fp32_pos(-1e-6) is False
    assert kpool_direct_a3._is_valid_fp32_pos(1e-42) is False  # FP32 subnormal
    assert kpool_direct_a3._is_valid_fp32_pos(float("inf")) is False
    assert kpool_direct_a3._is_valid_fp32_pos(True) is False


def test_kpool_backend_keeps_unscaled_head_weight_for_exact_rounding():
    # Confirm _head_weight_scaled_f32 was intentionally omitted (exact float32->bf16->scale order).
    src = Path_text = indexer_kpool.__file__
    assert src is not None
    with open(src, encoding="utf-8") as fh:
        content = fh.read()
    assert "_head_weight_scaled_f32" not in content


def _aligned_tensor(shape: tuple[int, ...], dtype: torch.dtype, align_bytes: int = 64) -> torch.Tensor:
    numel = 1
    for s in shape:
        numel *= s
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    pad_elems = align_bytes // elem_bytes
    raw = torch.zeros(numel + pad_elems, dtype=dtype)
    rem = raw.data_ptr() % align_bytes
    off = 0 if rem == 0 else (align_bytes - rem) // elem_bytes
    return raw[off : off + numel].view(shape)


def test_kpool_direct_shared_padded_pool_requires_opt_in_and_valid_layout(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    # Match production GLM-5.3-Flash small-page slab (page_size_bytes = 8192 = 8 * 256 * 4 = 32 * 128 * 2).
    num_blocks = 4
    page_rows = 8
    slab = _aligned_tensor((num_blocks * page_rows * 256,), torch.float32, align_bytes=64)
    tail_cache = torch.as_strided(slab, size=(num_blocks, 7, 256), stride=(page_rows * 256, 256, 1))
    indexer_cache = torch.as_strided(
        slab.view(torch.bfloat16), size=(num_blocks, 32, 1, 128), stride=(32 * 128, 128, 128, 1)
    )
    assert kpool_direct_a3._byte_spans_overlap(kpool_direct_a3._tensor_byte_span(tail_cache), kpool_direct_a3._tensor_byte_span(indexer_cache)) is True
    assert kpool_direct_a3._is_valid_shared_glm_page_backing(tail_cache, indexer_cache, page_rows) is True

    captured_calls = []

    def _fake_op_run(*args):
        captured_calls.append(args)
        return True

    hidden = _aligned_tensor((4, 16), torch.bfloat16, align_bytes=64)
    key_w = _aligned_tensor((128, 16), torch.bfloat16, align_bytes=64)
    gate_w = _aligned_tensor((128, 16), torch.bfloat16, align_bytes=64)
    ape = _aligned_tensor((4, 128), torch.float32, align_bytes=64)
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    start_offsets = torch.tensor([0], dtype=torch.int32)
    # Tail uses physical block 1 (rows 8..14); indexer writes to disjoint physical block 2 (slots 64..67).
    history_indices = torch.tensor([[8, 9, 10, 11]], dtype=torch.int64)
    write_indices = torch.tensor([[12, 13, 14, 8]], dtype=torch.int64)
    slot_mapping = torch.tensor([64, 65, 66, 67], dtype=torch.int64)
    overflow = _aligned_tensor((16,), torch.float32, align_bytes=64)

    idx_meta = SimpleNamespace(
        query_metadata=None,
        query_start_loc=qsl,
        keypool_start_offsets=start_offsets,
        slot_mapping=slot_mapping,
    )
    tail_meta = SimpleNamespace(
        cann_inputs=SimpleNamespace(
            history_indices=history_indices,
            write_indices=write_indices,
            page_rows=page_rows,
            retained_indices=None,
        )
    )

    fake_dev = SimpleNamespace(type="npu", index=0)
    ready_op = Mock(side_effect=[RuntimeError("ACL runtime not ready"), RuntimeError("ACL runtime not ready"), None])
    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(kpool_direct_a3, "_is_nd_format", return_value=True),
        patch.object(kpool_direct_a3, "_is_capturing", return_value=False),
        patch.object(kpool_direct_a3, "_is_a3_device", return_value=True),
        patch.object(kpool_direct_a3, "_get_registered_ops", return_value=(_fake_op_run, ready_op)),
        patch.object(kpool_direct_a3, "_READY_DEVICES", set()),
        patch.object(kpool_direct_a3, "_get_overflow_buf", return_value=overflow),
    ):
        # 1. Default (allow_shared_page_backing=False) must REJECT overlapping tail_cache & indexer_cache.
        ok_default = kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden, key_w, gate_w, ape, None, None,
            tail_cache, indexer_cache, idx_meta, tail_meta,
            pool_size=4, head_dim=128, norm_eps=1e-6,
        )
        assert ok_default is False
        assert len(captured_calls) == 0

        assert kpool_direct_a3.prepare_kpool_direct_ready(0) is False
        ready_op.assert_called_once_with(0)
        assert not kpool_direct_a3._READY_DEVICES

        # A readiness error must return to stock CANN before projecting or launching.
        with patch.object(kpool_direct_a3.F, "linear") as linear:
            assert kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden, key_w, gate_w, ape, None, None,
                tail_cache, indexer_cache, idx_meta, tail_meta,
                pool_size=4, head_dim=128, norm_eps=1e-6,
                allow_shared_page_backing=True,
            ) is False
        linear.assert_not_called()
        assert ready_op.call_count == 2
        assert not captured_calls
        assert not kpool_direct_a3._READY_DEVICES

        # 2. Authorized GLM-Next shared-page path retries readiness and succeeds.
        with patch.object(kpool_direct_a3, "_tensor_byte_span", wraps=kpool_direct_a3._tensor_byte_span) as span:
            ok_allowed = kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden, key_w, gate_w, ape, None, None,
                tail_cache, indexer_cache, idx_meta, tail_meta,
                pool_size=4, head_dim=128, norm_eps=1e-6,
                allow_shared_page_backing=True,
            )
        assert ok_allowed is True
        assert span.call_count == 12
        assert len({id(call.args[0]) for call in span.call_args_list}) == 12
        assert len(captured_calls) == 1
        assert captured_calls[0][-1] is True
        assert ready_op.call_count == 3

        norm_w = _aligned_tensor((128,), torch.float32, align_bytes=64)
        norm_b = _aligned_tensor((128,), torch.float32, align_bytes=64)
        with patch.object(kpool_direct_a3, "_tensor_byte_span", wraps=kpool_direct_a3._tensor_byte_span) as span:
            assert kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden, key_w, gate_w, ape, norm_w, norm_b,
                tail_cache, indexer_cache, idx_meta, tail_meta,
                pool_size=4, head_dim=128, norm_eps=1e-6,
                allow_shared_page_backing=True,
            )
        assert span.call_count == 14
        assert len({id(call.args[0]) for call in span.call_args_list}) == 14
        captured_calls.pop()

        # 3. Even with allow_shared_page_backing=True, shifted base pointer must be REJECTED.
        shifted_indexer = torch.as_strided(
            slab.view(torch.bfloat16)[128:], size=(num_blocks - 1, 32, 1, 128), stride=(32 * 128, 128, 128, 1)
        )
        ok_shifted = kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden, key_w, gate_w, ape, None, None,
            tail_cache, shifted_indexer, idx_meta, tail_meta,
            pool_size=4, head_dim=128, norm_eps=1e-6,
            allow_shared_page_backing=True,
        )
        assert ok_shifted is False
        assert len(captured_calls) == 1

        # 4. Same base pointer but mismatched total block count must independently be REJECTED.
        short_indexer = indexer_cache[:-1]
        assert short_indexer.data_ptr() == tail_cache.data_ptr()
        ok_short = kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden, key_w, gate_w, ape, None, None,
            tail_cache, short_indexer, idx_meta, tail_meta,
            pool_size=4, head_dim=128, norm_eps=1e-6,
            allow_shared_page_backing=True,
        )
        assert ok_short is False
        assert len(captured_calls) == 1

        # 5. Large batch/token counts beyond old 32/128 ceilings (e.g. B=96, T=384) with distinct live destinations.
        big_b, big_t = 96, 384
        big_blocks = big_b + 16
        big_slab = _aligned_tensor((big_blocks * page_rows * 256,), torch.float32, align_bytes=64)
        big_tail = torch.as_strided(big_slab, size=(big_blocks, 7, 256), stride=(page_rows * 256, 256, 1))
        big_idx = torch.as_strided(
            big_slab.view(torch.bfloat16), size=(big_blocks, 32, 1, 128), stride=(32 * 128, 128, 128, 1)
        )
        big_hidden = _aligned_tensor((big_t, 16), torch.bfloat16, align_bytes=64)
        big_qsl = torch.arange(0, big_t + 1, 4, dtype=torch.int32)
        big_soff = torch.zeros(big_b, dtype=torch.int32)
        big_hist = torch.full((big_b, 4), -1, dtype=torch.int64)
        # Distinct tail pages [0..95] and distinct indexer pages [96..111] (32 slots/page -> 512 slots >= 384)
        big_write = (torch.arange(big_b, dtype=torch.int64)[:, None] * page_rows) + torch.arange(4, dtype=torch.int64)
        big_slots = torch.full((big_t,), -1, dtype=torch.int64)
        big_slots[3::4] = 96 * 32 + torch.arange(big_b, dtype=torch.int64)
        big_idx_meta = SimpleNamespace(
            query_metadata=None,
            query_start_loc=big_qsl,
            keypool_start_offsets=big_soff,
            slot_mapping=big_slots,
        )
        big_tail_meta = SimpleNamespace(
            cann_inputs=SimpleNamespace(
                history_indices=big_hist,
                write_indices=big_write,
                page_rows=page_rows,
                retained_indices=None,
            )
        )
        ok_big = kpool_direct_a3.try_direct_keypool_compress_and_write(
            big_hidden, key_w, gate_w, ape, None, None,
            big_tail, big_idx, big_idx_meta, big_tail_meta,
            pool_size=4, head_dim=128, norm_eps=1e-6,
            allow_shared_page_backing=True,
        )
        assert ok_big is True
        assert len(captured_calls) == 2


def test_kpool_direct_device_grid_stride_parity(monkeypatch):
    """Device parity for grid-stride KeyPool (B=96 > AIV count, T=384) with distinct live destinations."""
    import pytest

    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")
    dev_name = str(getattr(npu_mod.get_device_properties(0), "name", ""))
    if not dev_name.startswith("Ascend910_93"):
        pytest.skip(f"Ascend 910C A3 device required (got {dev_name!r})")

    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    dev = torch.device("npu:0")
    assert kpool_direct_a3.prepare_kpool_direct_ready(dev) is True

    torch.manual_seed(41)
    B, L, page_rows = 96, 4, 8
    T = B * L
    hidden = torch.randn((T, 64), dtype=torch.bfloat16, device=dev) * 0.2
    key_w = torch.randn((128, 64), dtype=torch.bfloat16, device=dev) * 0.2
    gate_w = torch.randn((128, 64), dtype=torch.bfloat16, device=dev) * 0.2
    ape = torch.randn((4, 128), dtype=torch.float32, device=dev) * 0.1
    norm_w = torch.randn((128,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    norm_b = torch.randn((128,), dtype=torch.float32, device=dev) * 0.1

    tail_backing = torch.zeros((B, page_rows, 256), dtype=torch.float32, device=dev)
    tail_cache = tail_backing[:, :7, :]
    indexer_cache = torch.zeros((8, 32, 1, 128), dtype=torch.bfloat16, device=dev)
    qsl = torch.arange(0, T + 1, L, dtype=torch.int32, device=dev)
    start_offsets = torch.tensor([r % 4 for r in range(B)], dtype=torch.int32, device=dev)
    history_indices = torch.full((B, 4), -1, dtype=torch.int64, device=dev)
    write_indices = (torch.arange(B, dtype=torch.int64, device=dev)[:, None] * page_rows) + torch.arange(
        4, dtype=torch.int64, device=dev
    )
    slot_mapping = torch.full((T,), -1, dtype=torch.int64, device=dev)
    for r in range(B):
        s_off = r % 4
        comp_step = 3 - s_off
        slot_mapping[r * L + comp_step] = r

    idx_meta = SimpleNamespace(
        query_metadata=None,
        query_start_loc=qsl,
        keypool_start_offsets=start_offsets,
        slot_mapping=slot_mapping,
    )
    tail_meta = SimpleNamespace(
        cann_inputs=SimpleNamespace(
            history_indices=history_indices,
            write_indices=write_indices,
            page_rows=page_rows,
            retained_indices=None,
        )
    )

    tail_ver_before = tail_cache._version
    idx_ver_before = indexer_cache._version
    ok = kpool_direct_a3.try_direct_keypool_compress_and_write(
        hidden, key_w, gate_w, ape, norm_w, norm_b,
        tail_cache, indexer_cache, idx_meta, tail_meta,
        pool_size=4, head_dim=128, norm_eps=1e-6,
    )
    assert ok is True
    assert tail_cache._version > tail_ver_before
    assert indexer_cache._version > idx_ver_before
    torch.npu.synchronize()

    # Exact FP32/BF16 reference across all 96 requests
    k_lin = torch.nn.functional.linear(hidden.cpu(), key_w.cpu()).float()
    g_lin = torch.nn.functional.linear(hidden.cpu(), gate_w.cpu()).float()
    mean = k_lin.mean(dim=-1, keepdim=True)
    var = ((k_lin - mean) ** 2).mean(dim=-1, keepdim=True)
    k_norm = (k_lin - mean) / torch.sqrt(var + 1e-6) * norm_w.cpu() + norm_b.cpu()
    ape_c = ape.cpu()
    ref_tail = torch.zeros_like(tail_cache.cpu())
    ref_idx = torch.zeros_like(indexer_cache.cpu())
    for r in range(B):
        s_off = r % 4
        ring_k = torch.zeros((4, 128), dtype=torch.float32)
        ring_g = torch.zeros((4, 128), dtype=torch.float32)
        for step in range(L):
            tok = r * L + step
            pos = (s_off + step) & 3
            ring_k[pos] = k_norm[tok]
            ring_g[pos] = g_lin[tok]
            if pos == 3:
                logits = ring_g + ape_c
                p = torch.softmax(logits, dim=0).to(torch.bfloat16).float()
                pooled = (p * ring_k).sum(dim=0).to(torch.bfloat16)
                ref_idx[r // 32, r % 32, 0] = pooled
        final_len = (s_off + L) & 3
        for p_idx in range(final_len):
            ref_tail[r, p_idx, :128] = ring_k[p_idx]
            ref_tail[r, p_idx, 128:] = ring_g[p_idx]

    torch.testing.assert_close(tail_cache.cpu(), ref_tail, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(indexer_cache.cpu().float(), ref_idx.float(), atol=2e-2, rtol=2e-2)


def test_capture_diag_loggers_use_vllm_logger_and_log_kpool_reject_once(monkeypatch):
    import importlib

    try:
        from vllm.logger import logger as vllm_logger
    except ImportError:
        vllm_logger = None

    if vllm_logger is not None:
        for modname in (
            "vllm_ascend.attention.sfa_nope512_a3",
            "vllm_ascend.models.glm5next.kda",
            "vllm_ascend.models.glm5next.ops.direct_kda_3in1_a3",
            "vllm_ascend.models.glm5next.ops.hc_fused_a3",
            "vllm_ascend.ops.kpool_direct_a3",
        ):
            mod = importlib.import_module(modname)
            assert mod.logger is vllm_logger, f"{modname}.logger must bind to vllm.logger.logger"

    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    monkeypatch.setattr(kpool_direct_a3, "_KPOOL_CAPTURE_LOGGED", set())

    hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
    w = torch.zeros((128, 16), dtype=torch.bfloat16)
    ape = torch.zeros((4, 128), dtype=torch.float32)
    tail = torch.zeros((1, 7, 256), dtype=torch.float32)
    idx_cache = torch.zeros((1, 32, 1, 128), dtype=torch.bfloat16)
    idx_meta = SimpleNamespace(
        query_metadata=None,
        query_start_loc=None,
        keypool_start_offsets=None,
        slot_mapping=None,
    )
    tail_meta = SimpleNamespace(cann_inputs=None)
    fake_dev = SimpleNamespace(type="npu", index=0)

    logged: list[tuple] = []
    # CPU input must never probe NPU capture state.
    with patch.object(
        kpool_direct_a3, "_is_capturing", side_effect=AssertionError("CPU path must not probe capture")
    ):
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden, w, w, ape, None, None, tail, idx_cache, idx_meta, tail_meta,
                pool_size=4, head_dim=128, norm_eps=1e-6,
            )
            is False
        )

    # Probe exception on eager path must fail closed for safety WITHOUT emitting/poisoning capture diagnostics.
    throwing_npu = SimpleNamespace(
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("probe fail")),
    )
    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(torch, "npu", throwing_npu, create=True),
        patch.object(kpool_direct_a3, "_is_forward_context_capturing", return_value=False),
        patch.object(kpool_direct_a3.logger, "info", side_effect=lambda *a: logged.append(a)),
    ):
        assert kpool_direct_a3._is_capturing(fake_dev) is True
        assert kpool_direct_a3._is_capturing(fake_dev, fail_closed=False) is False
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden, w, w, ape, None, None, tail, idx_cache, idx_meta, tail_meta,
                pool_size=4, head_dim=128, norm_eps=1e-6,
            )
            is False
        )
        assert logged == []
        assert kpool_direct_a3._KPOOL_CAPTURE_LOGGED == set()

    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(kpool_direct_a3.logger, "info", side_effect=lambda *a: logged.append(a)),
    ):
        with patch.object(kpool_direct_a3, "_is_capturing", return_value=False):
            assert (
                kpool_direct_a3.try_direct_keypool_compress_and_write(
                    hidden, w, w, ape, None, None, tail, idx_cache, idx_meta, tail_meta,
                    pool_size=4, head_dim=128, norm_eps=1e-6,
                )
                is False
            )
            assert logged == []

        with patch.object(kpool_direct_a3, "_is_capturing", return_value=True):
            for _ in range(2):
                assert (
                    kpool_direct_a3.try_direct_keypool_compress_and_write(
                        hidden, w, w, ape, None, None, tail, idx_cache, idx_meta, tail_meta,
                        pool_size=4, head_dim=128, norm_eps=1e-6,
                    )
                    is False
                )
            assert (
                kpool_direct_a3.try_direct_keypool_compress_and_write(
                    hidden, w, w, ape, None, None, tail, idx_cache, idx_meta, tail_meta,
                    pool_size=8, head_dim=128, norm_eps=1e-6,
                )
                is False
            )
            assert (
                kpool_direct_a3.try_direct_keypool_compress_and_write(
                    torch.zeros((), dtype=torch.bfloat16), w, w, ape, None, None, tail, idx_cache, idx_meta, tail_meta,
                    pool_size=4, head_dim=128, norm_eps=1e-6,
                )
                is False
            )
            assert [entry[1:] for entry in logged] == [
                (4, 0, "miss_missing_metadata"),
                (4, 0, "miss_pool_or_head_dim"),
                (0, 0, "miss_hidden_rank"),
            ]


def test_kpool_direct_keeps_stock_nonempty_indexer_and_skips_safe_metadata_refresh(monkeypatch):
    """VLLM_ASCEND_INDEXER_KPOOL_DIRECT=1 accelerates Part A write only and keeps stock nonempty top-k."""
    import functools

    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")

    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
    from vllm_ascend.ops import cann_keypool as cann_adapters

    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=4),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=()),
        model_config=SimpleNamespace(max_model_len=512),
    )
    kv_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        model_version="glm5_next",
        tokens_per_state=4,
    )
    with patch.object(indexer_kpool, "enable_dsa_cp", return_value=False):
        builder = indexer_kpool.AscendIndexerKPoolMetadataBuilder(
            kv_spec, ["model.layers.0.indexer.k_cache"], config, torch.device("cpu")
        )

    common = SimpleNamespace(
        num_reqs=2,
        num_input_tokens=8,
        num_actual_tokens=8,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        seq_lens=torch.tensor([16, 20], dtype=torch.int32),
        positions=torch.arange(8, dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int32),
        block_table_tensor=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
    )

    def _fake_build_keypool_metadata(common_meta, buffers, num_cache_tokens, *_args, **_kwargs):
        n = common_meta.num_reqs
        return (
            buffers.positions[:num_cache_tokens],
            buffers.slot_mapping[:num_cache_tokens],
            buffers.seq_lens[:n].fill_(4),
            buffers.raw_seq_lens[:n].fill_(16),
            buffers.query_start_loc[: n + 1].copy_(common_meta.query_start_loc),
            buffers.cum_query_lens[:n].copy_(torch.tensor([4, 8], dtype=torch.int64)),
            buffers.start_pos[:n].zero_(),
            buffers.pool_tail[:n].zero_(),
        )

    fake_triton_mod = SimpleNamespace(
        build_keypool_metadata=_fake_build_keypool_metadata,
        build_safe_nonempty_metadata=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("build_safe_nonempty_metadata must not be called")
        ),
        pack_keypool_indices=lambda indices, *a, **kw: indices,
        write_keypool_caches=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("stock write_keypool_caches must be bypassed when Part A succeeds")
        ),
    )

    with patch.object(indexer_kpool, "import_module", return_value=fake_triton_mod):
        meta = builder.build(0, common)

    for attr in ("safe_cum_query_lens", "safe_seq_lens", "safe_tails", "safe_block_table"):
        assert not hasattr(meta, attr)

    backend = indexer_kpool.Glm5NextKPoolIndexerBackend.__new__(indexer_kpool.Glm5NextKPoolIndexerBackend)
    torch.nn.Module.__init__(backend)
    fake_ops_ns = SimpleNamespace(
        key_pool=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("stock key_pool must be bypassed")),
        pool_key_indexer=lambda *a, **kw: (torch.zeros((8, 1, 2051), dtype=torch.int32), None),
    )

    def _fake_import(name: str):
        if name == "cann_ops_transformer":
            return SimpleNamespace()
        if name == "vllm_ascend.ops.cann_keypool":
            return cann_adapters
        if name == "vllm_ascend.ops.triton.glm5_next_cann_keypool":
            return fake_triton_mod
        raise AssertionError(f"unexpected import: {name}")

    with (
        patch.object(indexer_kpool, "import_module", side_effect=_fake_import),
        patch.object(torch.ops, "cann_ops_transformer", fake_ops_ns, create=True),
    ):
        backend._init_cann_ops()

    assert not hasattr(backend, "_pool_key_indexer_raw")
    assert isinstance(backend._pool_key_indexer, functools.partial)
    assert backend._pool_key_indexer.func is cann_adapters.pool_key_indexer_nonempty
    assert backend._pool_key_indexer.args == (fake_ops_ns.pool_key_indexer,)

    nonempty_calls: list[tuple] = []
    fake_indices = torch.full((8, 1, 2051), 7, dtype=torch.int32)
    backend._pool_key_indexer = lambda *a, **kw: (nonempty_calls.append((a, kw)) or (fake_indices, None))
    backend._prepare_keypool_state = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("stock prepare_keypool_state must be bypassed")
    )
    backend.topk_tokens = 2048
    backend.index_kpool = 4
    backend.head_dim = 128
    backend.topk_indices_buffer = None
    backend.k_norm = SimpleNamespace(eps=1e-6)
    backend.k_cache = None
    backend.tail_cache = None
    backend.index_kpool_compress_ape = torch.zeros((4, 128), dtype=torch.float32)
    backend._key_weight = torch.zeros((128, 16), dtype=torch.bfloat16)
    backend._gate_weight = torch.zeros((128, 16), dtype=torch.bfloat16)
    backend._norm_weight_f32 = None
    backend._norm_bias_f32 = None

    hidden = torch.zeros((8, 16), dtype=torch.bfloat16)
    q_values = torch.zeros((8, 64, 128), dtype=torch.bfloat16)
    weights = torch.zeros((8, 64), dtype=torch.float32)
    idx_cache = torch.zeros((4, 32, 1, 128), dtype=torch.bfloat16)
    tail_cache = torch.zeros((4, 7, 256), dtype=torch.float32)
    tail_meta = indexer_kpool.AscendIndexerKPoolTailMetadata(
        block_table=common.block_table_tensor[:, :1],
        slot_mapping=common.slot_mapping,
        block_size=7,
        cann_inputs=SimpleNamespace(),
    )

    with (
        patch.object(indexer_kpool, "try_direct_keypool_compress_and_write", return_value=True) as mock_direct,
        patch.object(
            indexer_kpool,
            "get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=indexer_kpool.CUDAGraphMode.NONE),
        ),
    ):
        out = backend._forward_cann(
            hidden,
            q_values,
            weights,
            idx_cache,
            tail_cache,
            meta,
            tail_meta,
            compute_topk=True,
        )

    assert mock_direct.call_count == 1
    assert len(nonempty_calls) == 1
    assert out is fake_indices
