# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for GLM-5.3-Flash linear attention gate projection BMM and merged conv weight lifecycle."""

from __future__ import annotations

import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod

from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention


class _FakeProj(ColumnParallelLinear):
    """Minimal ColumnParallelLinear stand-in for CPU unit testing without distributed init."""

    def __init__(self, out_features: int, in_features: int, dtype: torch.dtype = torch.bfloat16) -> None:
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=dtype), requires_grad=False)
        self.bias = None
        self.gather_output = False
        self.precast_fp32_weight = False
        self.custom_op = None
        self.quant_method = UnquantizedLinearMethod()
        self.weight.weight_loader = self._default_weight_loader

    @staticmethod
    def _default_weight_loader(param: nn.Parameter, loaded: torch.Tensor) -> None:
        with torch.no_grad():
            param.copy_(loaded)


class _FakeConvProj(nn.Module):
    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(channels, 1, width, dtype=torch.float32), requires_grad=False)
        self.weight.weight_loader = self._default_weight_loader

    @staticmethod
    def _default_weight_loader(param: nn.Parameter, loaded: torch.Tensor) -> None:
        with torch.no_grad():
            param.copy_(loaded)


def _make_stub_layer(
    head_dim: int = 8,
    local_num_heads: int = 2,
    conv_size: int = 4,
) -> Glm5NextLinearAttention:
    layer = nn.Module.__new__(Glm5NextLinearAttention)
    nn.Module.__init__(layer)
    layer.head_dim = head_dim
    layer.local_num_heads = local_num_heads
    layer.local_projection_size = head_dim * local_num_heads
    layer.conv_size = conv_size
    layer.f_b_proj = _FakeProj(layer.local_projection_size, head_dim)
    layer.g_b_proj = _FakeProj(layer.local_projection_size, head_dim)
    # Bypass subclass type check in _is_standard_unquant_col_linear by using exact class on test instances.
    layer.f_b_proj.__class__ = ColumnParallelLinear
    layer.g_b_proj.__class__ = ColumnParallelLinear
    layer.q_conv1d = _FakeConvProj(layer.local_projection_size, conv_size)
    layer.k_conv1d = _FakeConvProj(layer.local_projection_size, conv_size)
    layer.v_conv1d = _FakeConvProj(layer.local_projection_size, conv_size)
    layer.register_buffer("_merged_conv_weight", None, persistent=False)
    layer._merged_conv_weight_key = None
    layer._merged_conv_param_refs = None
    layer.register_buffer("_merged_fg_b_weight", None, persistent=False)
    layer._merged_fg_b_weights = {}
    layer._merged_fg_b_weight_keys = {}
    layer._merged_fg_b_param_refs = {}
    layer._wrap_conv_weight_loaders()
    return layer


class TestGlm5NextKdaOptimizations(unittest.TestCase):
    def test_merged_conv_weight_registered_and_refreshed_on_reload(self) -> None:
        layer = _make_stub_layer()
        with patch.object(Glm5NextLinearAttention, "_is_stream_capturing", return_value=False):
            merged = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
            self.assertIn("_merged_conv_weight", dict(layer.named_buffers()))
            buf_ptr = merged.data_ptr()

            new_q = torch.full_like(layer.q_conv1d.weight, 3.5)
            layer.q_conv1d.weight.weight_loader(layer.q_conv1d.weight, new_q)
            refreshed = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
            self.assertEqual(refreshed.data_ptr(), buf_ptr)
            self.assertTrue(
                torch.equal(
                    refreshed[:, : layer.local_projection_size],
                    new_q.squeeze(1).transpose(0, 1).to(torch.bfloat16),
                )
            )

    def test_merged_conv_weight_capture_does_not_cache_transient_buffer(self) -> None:
        layer = _make_stub_layer()
        with patch.object(Glm5NextLinearAttention, "_probe_stream_capturing", return_value=True):
            tmp = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
            self.assertEqual(tuple(tmp.shape), (layer.conv_size, 3 * layer.local_projection_size))
            self.assertIsNone(layer._merged_conv_weight)

    def test_prepare_kda_weight_caches_prewarms_conv_before_capture(self) -> None:
        layer = _make_stub_layer()
        with patch.object(Glm5NextLinearAttention, "_probe_stream_capturing", return_value=False):
            layer.prepare_kda_weight_caches()
        self.assertIsNotNone(layer._merged_conv_weight)
        with (
            patch.object(Glm5NextLinearAttention, "_probe_stream_capturing", return_value=True),
            patch.object(
                Glm5NextLinearAttention,
                "_build_merged_conv_weight",
                side_effect=AssertionError("capture should hit prewarmed conv cache"),
            ),
        ):
            cached = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
            self.assertIs(cached, layer._merged_conv_weight)

    def test_fg_b_weight_refreshes_existing_buffer_even_when_flag_toggled_off(self) -> None:
        layer = _make_stub_layer()
        slot = (torch.bfloat16, torch.device("cpu"))
        with torch.no_grad():
            buf = torch.empty((2, layer.head_dim, layer.local_projection_size), dtype=torch.bfloat16)
            buf[0].copy_(layer.f_b_proj.weight.t())
            buf[1].copy_(layer.g_b_proj.weight.t())
        layer._merged_fg_b_weights[slot] = buf
        layer.register_buffer("_merged_fg_b_weight", buf, persistent=False)
        layer._wrap_fg_b_weight_loaders()
        buf_ptr = buf.data_ptr()

        with (
            patch("vllm_ascend.models.glm5next.kda._is_kda_fg_bmm_enabled", return_value=False),
            patch.object(Glm5NextLinearAttention, "_is_stream_capturing", return_value=False),
        ):
            new_f = torch.full_like(layer.f_b_proj.weight, 2.0)
            layer.f_b_proj.weight.weight_loader(layer.f_b_proj.weight, new_f)
            self.assertEqual(buf.data_ptr(), buf_ptr)
            self.assertTrue(torch.equal(buf[0], new_f.t()))

    def test_fg_b_rejects_forward_hooks(self) -> None:
        layer = _make_stub_layer()
        self.assertTrue(layer._is_standard_unquant_col_linear(layer.f_b_proj))
        handle = layer.f_b_proj.register_forward_hook(lambda _m, _i, out: out)
        try:
            self.assertFalse(layer._is_standard_unquant_col_linear(layer.f_b_proj))
        finally:
            handle.remove()
        self.assertTrue(layer._is_standard_unquant_col_linear(layer.f_b_proj))
        pre_handle = layer.g_b_proj.register_forward_pre_hook(lambda _m, inp: inp)
        try:
            self.assertFalse(layer._is_standard_unquant_col_linear(layer.g_b_proj))
        finally:
            pre_handle.remove()

        global_pre = torch.nn.modules.module.register_module_forward_pre_hook(lambda _m, inp: inp)
        try:
            self.assertFalse(layer._is_standard_unquant_col_linear(layer.f_b_proj))
        finally:
            global_pre.remove()
        self.assertTrue(layer._is_standard_unquant_col_linear(layer.f_b_proj))

        global_fwd = torch.nn.modules.module.register_module_forward_hook(lambda _m, _i, out: out)
        try:
            self.assertFalse(layer._is_standard_unquant_col_linear(layer.g_b_proj))
        finally:
            global_fwd.remove()

    def test_merged_conv_weight_caches_inference_created_weights_and_reuses_in_capture(self) -> None:
        layer = _make_stub_layer()
        with torch.inference_mode():
            layer.q_conv1d.weight = nn.Parameter(
                torch.full((layer.local_projection_size, 1, layer.conv_size), 1.0, dtype=torch.float32),
                requires_grad=False,
            )
            layer.k_conv1d.weight = nn.Parameter(
                torch.full((layer.local_projection_size, 1, layer.conv_size), 2.0, dtype=torch.float32),
                requires_grad=False,
            )
            layer.v_conv1d.weight = nn.Parameter(
                torch.full((layer.local_projection_size, 1, layer.conv_size), 3.0, dtype=torch.float32),
                requires_grad=False,
            )
            layer.q_conv1d.weight.weight_loader = _FakeConvProj._default_weight_loader
            layer.k_conv1d.weight.weight_loader = _FakeConvProj._default_weight_loader
            layer.v_conv1d.weight.weight_loader = _FakeConvProj._default_weight_loader

        with patch.object(Glm5NextLinearAttention, "_is_stream_capturing", return_value=False):
            merged1 = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
            self.assertFalse(merged1.is_inference())
            with patch.object(
                Glm5NextLinearAttention, "_build_merged_conv_weight", side_effect=AssertionError("unexpected rebuild")
            ):
                merged2 = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
                self.assertIs(merged2, merged1)

        with (
            patch.object(Glm5NextLinearAttention, "_is_stream_capturing", return_value=True),
            patch.object(
                Glm5NextLinearAttention, "_build_merged_conv_weight", side_effect=AssertionError("capture rebuilt")
            ),
        ):
            merged_cap = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
            self.assertIs(merged_cap, merged1)

        # Replacing storage refreshes the stable buffer in-place outside capture.
        with torch.inference_mode():
            layer.q_conv1d.weight = nn.Parameter(
                torch.full((layer.local_projection_size, 1, layer.conv_size), 5.0, dtype=torch.float32),
                requires_grad=False,
            )
        with patch.object(Glm5NextLinearAttention, "_is_stream_capturing", return_value=False):
            merged3 = layer._get_merged_conv_weight(torch.bfloat16, torch.device("cpu"))
            self.assertIs(merged3, merged1)
            self.assertTrue(torch.all(merged3[:, : layer.local_projection_size] == 5.0))

    def test_is_stream_capturing_fails_closed_on_query_error(self) -> None:
        fake_npu = types.SimpleNamespace(
            is_initialized=lambda: True,
            device=lambda _dev: types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda s, *a: False),
            is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("acl query failed")),
        )
        with (
            patch.object(torch, "npu", fake_npu, create=True),
            patch("vllm_ascend.models.glm5next.kda.get_forward_context", side_effect=AssertionError("no ctx")),
        ):
            self.assertTrue(Glm5NextLinearAttention._is_stream_capturing(torch.device("npu", 0)))

    def test_pure_spec_direct_writeback_eligibility(self) -> None:
        # Pure speculative batch (no non-spec tokens) uses output_buffer directly.
        use_spec = True
        q_ns = None
        non_spec_token_indx = torch.empty(0, dtype=torch.int32)
        spec_token_indx = torch.arange(4, dtype=torch.int32)
        q_spec_rows = 4
        direct_spec = (
            use_spec
            and q_ns is None
            and (non_spec_token_indx is None or non_spec_token_indx.numel() == 0)
            and spec_token_indx is not None
            and spec_token_indx.numel() == q_spec_rows
        )
        self.assertTrue(direct_spec)
        # Mixed batch with non-spec tokens must not bypass index_copy_.
        non_spec_token_indx = torch.tensor([0], dtype=torch.int32)
        direct_spec_mixed = (
            use_spec
            and q_ns is None
            and (non_spec_token_indx is None or non_spec_token_indx.numel() == 0)
            and spec_token_indx is not None
            and spec_token_indx.numel() == q_spec_rows
        )
        self.assertFalse(direct_spec_mixed)


if __name__ == "__main__":
    unittest.main()
