# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for skipping empty FULL static ACLGraph replay synchronization."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor

from vllm_ascend.compilation import acl_graph
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper


def _make_config(has_kpool: bool = True, has_topk: bool = True):
    hf_text_cfg = SimpleNamespace(
        index_kpool=4 if has_kpool else None,
        index_topk=2048 if has_topk else None,
    )
    model_cfg = SimpleNamespace(hf_text_config=hf_text_cfg, hf_config=None)
    return SimpleNamespace(model_config=model_cfg)


def test_should_skip_empty_full_graph_replay_sync_checks_params_and_flag():
    params = SimpleNamespace(events={8: []}, handles={8: []}, attn_params={8: []})
    desc = SimpleNamespace(num_tokens=8)
    cfg = _make_config(has_kpool=True, has_topk=True)
    dense_glm_cfg = _make_config(has_kpool=True, has_topk=False)
    backend = object()

    with patch.object(acl_graph, "_graph_params", params), patch.object(
        acl_graph, "enable_sfa", return_value=False
    ), patch.object(
        acl_graph, "use_updatable_graph", return_value=False
    ):
        with patch.object(acl_graph.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", False):
            assert (
                acl_graph.should_skip_empty_full_graph_replay_sync(
                    vllm_config=cfg,
                    runtime_mode=CUDAGraphMode.FULL,
                    is_draft_model=False,
                    enable_enpu=False,
                    batch_descriptor=desc,
                    attn_backend=backend,
                )
                is False
            )

        with patch.object(acl_graph.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", True):
            # Unknown attn_backend must fail closed and retain synchronization.
            assert (
                acl_graph.should_skip_empty_full_graph_replay_sync(
                    vllm_config=cfg,
                    runtime_mode=CUDAGraphMode.FULL,
                    is_draft_model=False,
                    enable_enpu=False,
                    batch_descriptor=desc,
                    attn_backend=None,
                )
                is False
            )

            # Dense GLM (index_kpool set, index_topk=None) must retain synchronization.
            assert (
                acl_graph.should_skip_empty_full_graph_replay_sync(
                    vllm_config=dense_glm_cfg,
                    runtime_mode=CUDAGraphMode.FULL,
                    is_draft_model=False,
                    enable_enpu=False,
                    batch_descriptor=desc,
                    attn_backend=backend,
                )
                is False
            )

            assert (
                acl_graph.should_skip_empty_full_graph_replay_sync(
                    vllm_config=cfg,
                    runtime_mode=CUDAGraphMode.FULL,
                    is_draft_model=False,
                    enable_enpu=False,
                    batch_descriptor=desc,
                    attn_backend=backend,
                )
                is True
            )

            # Non-empty graph params must retain synchronization.
            params.attn_params[8] = [object()]
            assert (
                acl_graph.should_skip_empty_full_graph_replay_sync(
                    vllm_config=cfg,
                    runtime_mode=CUDAGraphMode.FULL,
                    is_draft_model=False,
                    enable_enpu=False,
                    batch_descriptor=desc,
                    attn_backend=backend,
                )
                is False
            )


def test_aclgraph_and_breakable_wrappers_use_real_skip_sync_helper():
    params = SimpleNamespace(events={8: []}, handles={8: []}, attn_params={8: []})
    desc = BatchDescriptor(num_tokens=8, num_reqs=1)
    cfg = _make_config(has_kpool=True, has_topk=True)
    backend = object()

    # 1) BreakableACLGraphWrapper fails closed without attn_backend and skips once wired.
    b_wrapper = BreakableACLGraphWrapper.__new__(BreakableACLGraphWrapper)
    b_wrapper.vllm_config = cfg
    b_wrapper.use_eagle = False
    b_wrapper.enable_enpu = False
    b_wrapper.attn_backend = None

    b_entry = SimpleNamespace(batch_descriptor=desc, output="ok")
    fc = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, batch_descriptor=desc)
    sync_mock = MagicMock()
    fake_npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=sync_mock))

    with patch.object(acl_graph, "_graph_params", params), patch.object(
        acl_graph.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", True
    ), patch.object(acl_graph, "use_updatable_graph", return_value=False), patch(
        "vllm_ascend.compilation.breakable_aclgraph.get_forward_context", return_value=fc
    ), patch(
        "vllm_ascend.compilation.breakable_aclgraph._EXTRA_CTX",
        SimpleNamespace(is_draft_model=False),
    ), patch.object(torch, "npu", fake_npu, create=True), patch(
        "vllm_ascend.compilation.breakable_aclgraph.BreakableCUDAGraphWrapper._replay", return_value=b_entry.output
    ):
        assert b_wrapper._replay(b_entry, (), {}) == "ok"
        assert sync_mock.call_count == 1

        b_wrapper.set_attn_backend(backend)
        assert b_wrapper._replay(b_entry, (), {}) == "ok"
        assert sync_mock.call_count == 1

    # 2) ACLGraphWrapper replay fails closed without attn_backend and skips once wired.
    a_wrapper = acl_graph.ACLGraphWrapper.__new__(acl_graph.ACLGraphWrapper)
    a_wrapper.vllm_config = cfg
    a_wrapper.runtime_mode = CUDAGraphMode.FULL
    a_wrapper.is_debugging_mode = False
    a_wrapper.use_eagle = False
    a_wrapper.enable_enpu = False
    a_wrapper._attn_backend = None
    a_wrapper._use_updatable_graph = False
    a_wrapper._is_sfa_or_kpool_model = acl_graph._is_sfa_or_kpool_model(cfg)
    replay_mock = MagicMock()
    a_wrapper.concrete_aclgraph_entries = {
        desc: acl_graph.ACLGraphEntry(batch_descriptor=desc, aclgraph=SimpleNamespace(replay=replay_mock), output="aok")
    }
    sync_mock.reset_mock()

    with patch.object(acl_graph, "_graph_params", params), patch.object(
        acl_graph.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", True
    ), patch.object(acl_graph, "use_updatable_graph", return_value=False), patch.object(
        acl_graph, "get_forward_context", return_value=fc
    ), patch.object(acl_graph, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False)), patch.object(
        torch, "npu", fake_npu, create=True
    ):
        assert a_wrapper() == "aok"
        assert sync_mock.call_count == 1

        a_wrapper.set_attn_backend(backend)
        assert a_wrapper() == "aok"
        assert sync_mock.call_count == 1
        assert replay_mock.call_count == 2


def test_sleep_reset_all_graph_params_clears_breakable_graphs():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper

    from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

    with patch.object(BreakableCUDAGraphWrapper, "clear_all_graphs") as clear_mock:
        AclGraphSleepWakeupManager.reset_all_graph_params()
        clear_mock.assert_called_once_with()
