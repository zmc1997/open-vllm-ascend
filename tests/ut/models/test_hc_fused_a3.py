# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the Ascend 910C fused hyper-connection bridge and sleep/reload safety."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.models.glm5next.ops import hc_fused_a3


def test_publish_slot_registers_non_persistent_buffer_on_module():
    mod = torch.nn.Module()
    t = torch.zeros((32, 24, 512), dtype=torch.float32)
    entry = hc_fused_a3._CacheEntry(
        tensor=t,
        version=1,
        data_ptr=t.data_ptr(),
        device=t.device,
        pending=None,
        dirty=False,
    )
    hc_fused_a3._publish_slot_locked(mod, "_hc_attn_fn_reord", entry)

    buffers = dict(mod.named_buffers())
    assert "_hc_attn_fn_reord" in buffers
    assert buffers["_hc_attn_fn_reord"] is t
    # Non-persistent so checkpoint state_dict stays clean.
    assert "_hc_attn_fn_reord" not in mod.state_dict()


def test_prepare_layer_hc_fused_cache_never_allocates_global_workspace_and_checks_a3_first():
    layer = torch.nn.Module()
    layer.mhc = True
    layer.is_mtp_layer = False
    layer.n = 4
    layer.hidden_size = 4096
    layer.hc_attn_fn = torch.nn.Parameter(torch.zeros((24, 16384), dtype=torch.float32), requires_grad=False)
    layer.hc_ffn_fn = None

    ws_mock = MagicMock()
    ops_mock = MagicMock()
    # Non-A3 check must reject before calling _get_registered_ops or _get_workspace.
    with patch.object(hc_fused_a3.ascend_envs, "VLLM_ASCEND_FUSED_HC_AIV", True), patch.object(
        hc_fused_a3, "_is_valid_hc_fn", side_effect=lambda t, **kw: t is not None
    ), patch.object(hc_fused_a3, "_is_capturing", return_value=False), patch.object(
        hc_fused_a3, "_is_a3_device", return_value=False
    ), patch.object(hc_fused_a3, "_get_registered_ops", ops_mock), patch.object(
        hc_fused_a3, "_get_workspace", ws_mock
    ), patch.object(torch, "npu", MagicMock(current_device=lambda: 0), create=True):
        assert hc_fused_a3.prepare_layer_hc_fused_cache(layer) is False
        ops_mock.assert_not_called()
        ws_mock.assert_not_called()

    # Even on A3, prepare_layer_hc_fused_cache must NEVER allocate _WORKSPACES during load_weights.
    fake_ops = (MagicMock(), MagicMock(), MagicMock(return_value=40), MagicMock())
    with patch.object(hc_fused_a3.ascend_envs, "VLLM_ASCEND_FUSED_HC_AIV", True), patch.object(
        hc_fused_a3, "_is_valid_hc_fn", side_effect=lambda t, **kw: t is not None
    ), patch.object(hc_fused_a3, "_is_capturing", return_value=False), patch.object(
        hc_fused_a3, "_is_a3_device", return_value=True
    ), patch.object(hc_fused_a3, "_get_registered_ops", return_value=fake_ops), patch.object(
        hc_fused_a3, "_ensure_device_ready", return_value=True
    ), patch.object(hc_fused_a3, "_get_cached_reordered_fn", return_value=torch.empty(1)), patch.object(
        hc_fused_a3, "_get_workspace", ws_mock
    ), patch.object(torch, "npu", MagicMock(current_device=lambda: 0), create=True):
        hc_fused_a3.prepare_layer_hc_fused_cache(layer)
        ws_mock.assert_not_called()


def test_decoder_layer_subclass_hc_post_override_bypasses_fused_path():
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    called: list[str] = []

    class _SubLayer(Glm5NextDecoderLayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.n = 4
            self.mhc_sinkhorn_iterations = 20
            self.rms_norm_eps = 1e-6
            self.hc_eps = 1e-6
            self.mhc_post_mult_value = 2.0

        def hc_post(self, x, residual, post, comb):
            called.append("sub_hc_post")
            return residual

        def hc_pre(self, x, hc_fn, hc_scale, hc_base, norm_weight=None, norm_eps=0.0):
            called.append("sub_hc_pre")
            return torch.zeros(1), torch.zeros(1), x

    sub = _SubLayer()
    t = torch.zeros(1)
    with patch(
        "vllm_ascend.models.glm5next.model.is_hc_fused_enabled",
        return_value=True,
    ), patch(
        "vllm_ascend.models.glm5next.model.try_fused_hc_post_pre_rmsnorm",
        side_effect=AssertionError("fused path must not bypass subclass override"),
    ):
        sub.hc_post_pre(t, t, t, t, t, t, t)
    assert called == ["sub_hc_post", "sub_hc_pre"]
