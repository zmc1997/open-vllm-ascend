# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest import mock

import torch
from vllm.model_executor.layers.linear import ColumnParallelLinear

from vllm_ascend.attention import sfa_mla_epilogue_quant_opt as opt
from vllm_ascend.device.device_op import BaseDeviceAdaptor
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


class _SubclassOverrideW8A8Method(AscendW8A8DynamicLinearMethod):
    def __init__(self):
        self.act_quant_type = torch.int8

    def apply(self, layer, x, bias=None):
        return x.quantized.to(x.output_dtype)


def _make_fake_linear(quant_method=None):
    layer = ColumnParallelLinear.__new__(ColumnParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.bias = None
    layer.return_bias = True
    layer.gather_output = False
    layer.base_layer = None
    layer.custom_op = None
    if quant_method is None:
        qm = AscendW8A8DynamicLinearMethod.__new__(AscendW8A8DynamicLinearMethod)
        qm.act_quant_type = torch.int8
        layer.quant_method = qm
    else:
        layer.quant_method = quant_method
    layer.output_size_per_partition = 16
    return layer


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_MLA_EPILOGUE_QUANT_OPT", raising=False)
    assert opt.is_mla_epilogue_quant_opt_enabled() is False
    monkeypatch.setenv("VLLM_ASCEND_MLA_EPILOGUE_QUANT_OPT", "1")
    assert opt.is_mla_epilogue_quant_opt_enabled() is True


def test_prepared_linear_rejects_hooks_and_forward_override():
    layer = _make_fake_linear()
    assert opt.is_w8a8_int8_prepared_linear_eligible(layer) is True

    layer._forward_hooks = {1: lambda *args: None}
    assert opt.is_w8a8_int8_prepared_linear_eligible(layer) is False
    layer._forward_hooks = {}

    layer._forward_pre_hooks = {1: lambda *args: None}
    assert opt.is_w8a8_int8_prepared_linear_eligible(layer) is False
    layer._forward_pre_hooks = {}

    global_pre = torch.nn.modules.module.register_module_forward_pre_hook(lambda _m, inp: inp)
    try:
        assert opt.is_w8a8_int8_prepared_linear_eligible(layer) is False
    finally:
        global_pre.remove()
    assert opt.is_w8a8_int8_prepared_linear_eligible(layer) is True

    layer.forward = lambda x: x
    assert opt.is_w8a8_int8_prepared_linear_eligible(layer) is False
    del layer.__dict__["forward"]

    layer.quant_method.apply = lambda *args, **kwargs: None
    assert opt.is_w8a8_int8_prepared_linear_eligible(layer) is False

    sub_layer = _make_fake_linear(quant_method=_SubclassOverrideW8A8Method())
    assert opt.is_w8a8_int8_prepared_linear_eligible(sub_layer) is False


def test_apply_prepared_w8a8_linear_zero_and_slice():
    layer = _make_fake_linear(quant_method=_SubclassOverrideW8A8Method())
    prep = PreparedLinearInput(
        torch.ones((4, 16), dtype=torch.int8),
        torch.ones((4,), dtype=torch.float32),
        torch.bfloat16,
    )
    out_zero = opt.apply_prepared_w8a8_linear(layer, prep, num_tokens=0)
    assert out_zero.shape == (0, 16)
    assert out_zero.dtype == torch.bfloat16

    out_slice = opt.apply_prepared_w8a8_linear(layer, prep, num_tokens=2)
    assert out_slice.shape == (2, 16)
    assert out_slice.dtype == torch.bfloat16


def test_zero_tailed_requires_monotonic_cpu_proof():
    sfa_impl = SimpleNamespace(qk_rope_head_dim=0, scale=1.0)
    q = torch.zeros((4, 1, 512), dtype=torch.bfloat16)
    q_pe = torch.zeros((4, 1, 0), dtype=torch.bfloat16)
    kv = torch.zeros((1, 128, 1, 528), dtype=torch.int8)
    bt = torch.zeros((2, 1), dtype=torch.int32)
    topk = torch.zeros((4, 1, 128), dtype=torch.int32)
    q_lens = torch.tensor([2, 4], dtype=torch.int32)
    k_lens = torch.tensor([8, 8], dtype=torch.int32)
    fake_out = torch.zeros((4, 1, 512), dtype=torch.bfloat16)

    with mock.patch("vllm_ascend.device.device_op.try_sfa_nope512_a3", return_value=fake_out):
        _, z_no_meta = BaseDeviceAdaptor._execute_kv_quant_sparse_flash_attention_vllm(
            sfa_impl, q, q_pe, kv, bt, topk, q_lens, k_lens, attn_metadata=None, return_zero_tailed=True
        )
        assert z_no_meta is False

        meta_false = SimpleNamespace(cum_query_lens=q_lens, cum_query_lens_monotonic=False)
        _, z_false = BaseDeviceAdaptor._execute_kv_quant_sparse_flash_attention_vllm(
            sfa_impl, q, q_pe, kv, bt, topk, q_lens, k_lens, attn_metadata=meta_false, return_zero_tailed=True
        )
        assert z_false is False

        meta_true = SimpleNamespace(cum_query_lens=q_lens, cum_query_lens_monotonic=True)
        _, z_true = BaseDeviceAdaptor._execute_kv_quant_sparse_flash_attention_vllm(
            sfa_impl, q, q_pe, kv, bt, topk, q_lens, k_lens, attn_metadata=meta_true, return_zero_tailed=True
        )
        assert z_true is True
