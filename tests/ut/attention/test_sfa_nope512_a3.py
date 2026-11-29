# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the Ascend 910C NoPE-512 mixed-core SFA bridge."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.attention import sfa_nope512_a3


def test_preload_sfa_nope512_warms_hw_core_limits_outside_capture():
    warm_mock = MagicMock()
    fake_ops = (MagicMock(), MagicMock(), MagicMock(), warm_mock)
    with patch.object(sfa_nope512_a3.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", True), patch.object(
        sfa_nope512_a3, "_is_capturing", return_value=False
    ), patch.object(sfa_nope512_a3, "_get_a3_core_info", return_value=(True, 20, 40)), patch.object(
        sfa_nope512_a3, "_get_registered_ops", return_value=fake_ops
    ):
        assert sfa_nope512_a3.preload_sfa_nope512_a3(0) is True
        warm_mock.assert_called_once_with(0)


def test_preload_sfa_nope512_skips_during_capture_or_when_disabled():
    warm_mock = MagicMock()
    with patch.object(sfa_nope512_a3.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", False):
        assert sfa_nope512_a3.preload_sfa_nope512_a3(0) is False

    with patch.object(sfa_nope512_a3.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", True), patch.object(
        sfa_nope512_a3, "_is_capturing", return_value=True
    ):
        assert sfa_nope512_a3.preload_sfa_nope512_a3(0) is False
        warm_mock.assert_not_called()


def test_try_sfa_nope512_rejects_disabled_or_lse_or_nonzero_rope():
    sfa_impl = SimpleNamespace(sfa_qsfa_tile_size=128, qk_rope_head_dim=0, scale=0.0625)
    ql = torch.empty((4, 16, 512), dtype=torch.bfloat16)
    qpe = torch.empty((4, 16, 0), dtype=torch.bfloat16)
    kv = torch.empty((2, 128, 1, 528), dtype=torch.int8)
    bt = torch.zeros((1, 2), dtype=torch.int32)
    idx = torch.zeros((4, 1, 64), dtype=torch.int32)
    aq = torch.tensor([4], dtype=torch.int32)
    akv = torch.tensor([16], dtype=torch.int32)

    with patch.object(sfa_nope512_a3.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", False):
        assert sfa_nope512_a3.try_sfa_nope512_a3(sfa_impl, ql, qpe, kv, bt, idx, aq, akv) is None

    with patch.object(sfa_nope512_a3.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", True):
        assert sfa_nope512_a3.try_sfa_nope512_a3(sfa_impl, ql, qpe, kv, bt, idx, aq, akv, return_lse=True) is None
        sfa_rope = SimpleNamespace(sfa_qsfa_tile_size=128, qk_rope_head_dim=64, scale=0.0625)
        assert sfa_nope512_a3.try_sfa_nope512_a3(sfa_rope, ql, qpe, kv, bt, idx, aq, akv) is None


def test_try_sfa_nope512_defers_storage_and_format_check_to_native_op():
    assert not hasattr(sfa_nope512_a3, "_is_nd_format")
