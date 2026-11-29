# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for deferred asynchronous Mamba state alignment eligibility."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from vllm_ascend.worker import model_runner_v1


def _make_runner(*, is_last_pp: bool = True, use_compress: bool = False, block_size: int = 128, opt_computed: int = 10, prev_drafts: int = 3, num_sched: int = 4, prev_state_idx: int = 0):
    runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    runner.use_async_scheduling = True
    runner.use_async_spec_decode = True
    runner.cache_config = SimpleNamespace(mamba_cache_mode="align")
    runner.use_compress = use_compress
    runner.with_prefill = False
    runner.is_pooling_model = False
    runner.broadcast_pp_output = False
    runner.sparse_kv_offload_enabled = False
    runner.kvpp = None
    runner.num_accepted_tokens_event = object()
    runner.valid_sampled_token_count_gpu = object()
    runner.input_batch = SimpleNamespace(
        req_ids=["r0"],
        prev_sampled_token_ids=object(),
        num_prompt_tokens=np.array([5], dtype=np.int32),
    )
    runner.mamba_state_idx = {"r0": prev_state_idx}
    runner.requests = {"r0": SimpleNamespace(num_computed_tokens=opt_computed)}
    runner.prev_num_draft_tokens = SimpleNamespace(np=np.array([prev_drafts], dtype=np.int32))
    mamba_bufs = SimpleNamespace(
        postprocess_align=SimpleNamespace(is_initialized=True, num_accepted_tokens_out=object()),
        preprocess=SimpleNamespace(mamba_spec=SimpleNamespace(block_size=block_size)),
    )
    runner._get_mamba_bufs = lambda: mamba_bufs
    sched = SimpleNamespace(
        finished_req_ids=[],
        preempted_req_ids=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=[]),
        num_scheduled_tokens={"r0": num_sched},
    )
    return runner, sched, {"r0": 0}, is_last_pp


def test_can_defer_mamba_align_gates():
    hw = SimpleNamespace(supports=lambda cap: True)
    with patch.object(model_runner_v1, "get_current_hardware_profile", return_value=hw):
        runner, sched, prev_map, _ = _make_runner()
        with patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)):
            # Defer flag off must return False without emitting a dependency warning.
            with patch.object(model_runner_v1.ascend_envs, "VLLM_ASCEND_ASYNC_MAMBA_DEFER", False), patch.object(
                model_runner_v1.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", False
            ), patch.object(model_runner_v1.logger, "warning_once") as warn_mock:
                assert runner._can_defer_mamba_align(sched, prev_map) is False
                warn_mock.assert_not_called()

            # Defer flag on without SKIP_SFA_REPLAY_SYNC must be rejected with warning_once.
            with patch.object(model_runner_v1.ascend_envs, "VLLM_ASCEND_ASYNC_MAMBA_DEFER", True), patch.object(
                model_runner_v1.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", False
            ), patch.object(model_runner_v1.logger, "warning_once") as warn_mock:
                assert runner._can_defer_mamba_align(sched, prev_map) is False
                warn_mock.assert_called_once()
                assert "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC=1" in warn_mock.call_args[0][0]

            # Both flags enabled with steady-state decode conditions must succeed.
            with patch.object(model_runner_v1.ascend_envs, "VLLM_ASCEND_ASYNC_MAMBA_DEFER", True), patch.object(
                model_runner_v1.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", True
            ):
                assert runner._can_defer_mamba_align(sched, prev_map) is True

        # Non-last pipeline parallel rank must be rejected.
        with patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=False)), patch.object(
            model_runner_v1.ascend_envs, "VLLM_ASCEND_ASYNC_MAMBA_DEFER", True
        ), patch.object(model_runner_v1.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", True):
            assert runner._can_defer_mamba_align(sched, prev_map) is False

        # Compressed model must be rejected.
        runner_c, sched_c, prev_c, _ = _make_runner(use_compress=True)
        with patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)), patch.object(
            model_runner_v1.ascend_envs, "VLLM_ASCEND_ASYNC_MAMBA_DEFER", True
        ), patch.object(model_runner_v1.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", True):
            assert runner_c._can_defer_mamba_align(sched_c, prev_c) is False

        # Crossing Mamba block boundary (block_size=16, opt_computed=14, num_sched=4 -> block 1 != 0) must be rejected.
        runner_b, sched_b, prev_b, _ = _make_runner(block_size=16, opt_computed=14, prev_drafts=3, num_sched=4, prev_state_idx=0)
        with patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)), patch.object(
            model_runner_v1.ascend_envs, "VLLM_ASCEND_ASYNC_MAMBA_DEFER", True
        ), patch.object(model_runner_v1.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", True):
            assert runner_b._can_defer_mamba_align(sched_b, prev_b) is False


def test_on_request_state_removed_pops_mamba_state_idx_and_handles_stub():
    # 1) Active runner with mamba_state_idx removes entry even when req_state is None.
    runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    runner._offload_request_states = None
    runner.use_score_encoder_cache = False
    runner.cached = {}
    runner.mamba_state_idx = {"r0": 2, "r1": 0}
    runner._on_request_state_removed("r0", None)
    assert runner.mamba_state_idx == {"r1": 0}

    # 2) __new__ stub with empty mamba_state_idx ignores missing req_id cleanly.
    stub = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    stub._offload_request_states = None
    stub.use_score_encoder_cache = False
    stub.cached = {}
    stub.mamba_state_idx = {}
    stub._on_request_state_removed("r0", None)


def test_execute_model_deferred_mamba_align_orders_wait_and_post_forward_sync():
    events: list[str] = []
    runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    runner.vllm_config = MagicMock()
    runner.ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(profiling_chunk_config=SimpleNamespace(enabled=False, need_timing=False))
    )
    runner.execute_model_state = None
    runner.speculative_config = None
    runner.use_async_scheduling = True
    runner.use_async_spec_decode = True
    runner.num_spec_tokens = 3
    runner._draft_token_ids = None
    runner.supports_mm_inputs = False
    runner.model_config = SimpleNamespace(
        is_encoder_decoder=False,
        use_mla=True,
        requires_raw_input_tokens=False,
        enforce_eager=False,
    )
    runner.cache_config = SimpleNamespace(mamba_cache_mode="align", kv_sharing_fast_prefill=False)
    runner.parallel_config = SimpleNamespace(
        distributed_executor_backend="mp",
        data_parallel_size=1,
        enable_dbo=False,
        num_ubatches=1,
    )
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.dcp_size = 1
    runner.use_compress = False
    runner.dynamic_eplb = False
    runner.cascade_attn_enabled = False
    runner.use_aux_hidden_state_outputs = False
    runner.broadcast_pp_output = False
    runner.is_pooling_model = False
    runner._has_sinks = False
    runner.kvpp = SimpleNamespace(scheduler=None, complete_forward=lambda: None)
    runner.mamba_state_idx = {"r0": 0, "done": 1}
    runner.requests = {"r0": SimpleNamespace(num_computed_tokens=10)}
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r0"],
        prev_req_id_to_index={"r0": 0},
        num_computed_tokens_cpu=np.array([10], dtype=np.int32),
    )
    runner.num_accepted_tokens = SimpleNamespace(np=np.zeros(4, dtype=np.int32))
    runner.num_accepted_tokens_event = SimpleNamespace(
        synchronize=lambda: events.append("event_sync"),
    )
    preprocess_bufs = SimpleNamespace(
        offset=5,
        _layer_copy_metadata={"stale": 1},
        _layer_copy_slices={"stale": 1},
        _layer_copy_staged=True,
        _layer_tensor_copy_pairs={"stale": 1},
        _tensor_copy_pairs=["stale"],
    )
    postprocess_align = SimpleNamespace(is_initialized=True, num_accepted_tokens_out=object())
    runner._get_mamba_bufs = lambda: SimpleNamespace(
        preprocess=preprocess_bufs,
        postprocess_align=postprocess_align,
    )
    runner.synchronize_input_prep = nullcontext
    runner._update_states = lambda _sched: (
        events.append("update_states") or (lambda: events.append("deferred_corr"))
    )
    runner._start_dump_data = lambda **_kw: None
    runner._prepare_inputs = lambda _sched, _np: (
        torch.tensor([0]),
        None,
        4,
        True,
    )
    runner._determine_batch_execution_and_padding = lambda **_kw: (
        model_runner_v1.CUDAGraphMode.NONE,
        SimpleNamespace(num_tokens=4, num_reqs=1),
        False,
        None,
        None,
    )
    runner._build_attention_metadata = lambda **_kw: ({}, None)
    runner._sanitize_placeholder_input_ids_for_forward = lambda *_a: None
    runner._preprocess = lambda *_a: (
        torch.zeros(4, dtype=torch.long), None, torch.zeros(4, dtype=torch.long), None, {}, None
    )
    runner._prepare_device_metadata_for_forward = lambda _m: None
    runner._restore_c8_mxfp_loaded_v_scales = lambda _s: None
    runner.maybe_get_kv_connector_output = lambda *_a, **_kw: nullcontext(None)
    runner._model_forward = lambda *_a, **_kw: (events.append("forward") or torch.zeros((4, 8)))
    runner.model = SimpleNamespace(compute_logits=lambda h: h)
    runner._sync_num_accepted_tokens = lambda n, has_prev_mapping: events.append(
        f"sync_acc:{n}:{has_prev_mapping}"
    )

    fake_stream = SimpleNamespace(
        wait_event=lambda ev: events.append(f"wait_event:{ev is runner.num_accepted_tokens_event}"),
        synchronize=lambda: events.append("stream_sync"),
    )
    fake_npu = SimpleNamespace(current_stream=lambda: fake_stream)
    sched = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={"r0": 4},
        finished_req_ids=["done"],
        preempted_req_ids=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"], resumed_req_ids=[], new_token_ids=[]),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
    )

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(model_runner_v1, "has_kv_transfer_group", return_value=False),
        patch.object(model_runner_v1, "has_ec_transfer", return_value=False),
        patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(world_size=1, is_last_rank=True)),
        patch.object(model_runner_v1, "record_function_or_nullcontext", return_value=nullcontext()),
        patch.object(model_runner_v1, "set_ascend_forward_context", return_value=nullcontext()),
        patch.object(model_runner_v1, "maybe_create_ubatch_slices", return_value=(None, None)),
        patch.object(model_runner_v1, "update_cos_sin"),
        patch.object(model_runner_v1, "enable_sp", return_value=False),
        patch.object(
            model_runner_v1.mamba_utils, "preprocess_mamba", side_effect=AssertionError("must skip preprocess_mamba")
        ),
        patch.object(model_runner_v1.mamba_utils, "do_mamba_copy_block") as mock_copy,
        patch.object(
            model_runner_v1.mamba_utils,
            "stage_postprocess_inputs_to_gpu",
            side_effect=lambda *_a: events.append("stage_post"),
        ),
    ):
        assert runner.execute_model(sched) is None

    assert runner.mamba_state_idx == {"r0": 0}
    assert preprocess_bufs.offset == 0
    assert preprocess_bufs._layer_copy_staged is False
    assert preprocess_bufs._tensor_copy_pairs == []
    mock_copy.assert_called_once_with(preprocess_bufs)
    assert events == [
        "wait_event:True",
        "update_states",
        "forward",
        "deferred_corr",
        "event_sync",
        "sync_acc:1:True",
        "stage_post",
    ]
    assert runner.execute_model_state is not None
