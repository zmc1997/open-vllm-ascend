# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NPU single-card parity and C++ guard tests for Atlas A3 fused hyper-connection kernel."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer
from vllm_ascend.models.glm5next.ops import hc_fused_a3

try:
    import torch_npu
except ImportError:  # pragma: no cover
    torch_npu = None  # type: ignore[assignment]

_HC_MULT = 4
_HIDDEN_D = 4096
_M_MIX = 24
_SINKHORN_ITERS = 20
_HC_NORM_EPS = 1e-6
_HC_EPS = 1e-6
_RMS_NORM_EPS = 1e-6
_POST_MULT = 2.0


def _require_a3_npu() -> tuple[torch.device, int]:
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or torch_npu is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")
    if not hc_fused_a3._is_a3_device(0, capturing=False):
        pytest.skip("Ascend A3 device required")
    core_count = hc_fused_a3._probe_aiv_core_count(0)
    if core_count < hc_fused_a3._CORE_NUM:
        pytest.skip("Ascend A3 device with >=32 vector cores required")
    assert hc_fused_a3._get_registered_ops(capturing=False) is not None, (
        "Expected torch.ops._C_ascend.glm5next_fused_hc_* registration on a qualifying A3 device"
    )
    return torch.device("npu:0"), core_count


def _make_inputs(device: torch.device, seq_len: int, seed: int = 1234):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((seq_len, _HIDDEN_D), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    residual = torch.randn((seq_len, _HC_MULT, _HIDDEN_D), generator=gen, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    post = torch.rand((seq_len, _HC_MULT, 1), generator=gen, dtype=torch.float32).to(device=device)
    comb_raw = torch.rand((seq_len, _HC_MULT, _HC_MULT), generator=gen, dtype=torch.float32) + 0.1
    comb = (comb_raw / comb_raw.sum(dim=-1, keepdim=True)).to(device=device)
    hc_fn = (torch.randn((_M_MIX, _HC_MULT * _HIDDEN_D), generator=gen, dtype=torch.float32) * 0.02).to(device=device)
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    hc_base = (torch.randn((_M_MIX,), generator=gen, dtype=torch.float32) * 0.05).to(device=device)
    norm_weight = (1.0 + 0.1 * torch.randn((_HIDDEN_D,), generator=gen, dtype=torch.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    return x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight


def _fp32_hc_pre(residual, hc_fn, hc_scale, hc_base, norm_weight):
    residual, hc_fn, hc_scale, hc_base, norm_weight = (
        tensor.cpu().float() for tensor in (residual, hc_fn, hc_scale, hc_base, norm_weight)
    )
    flat = residual.flatten(1)
    inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + _HC_NORM_EPS)
    pre, post, comb = (torch.nn.functional.linear(flat, hc_fn) * inv_rms).split(
        (_HC_MULT, _HC_MULT, _HC_MULT * _HC_MULT), dim=-1
    )
    pre = torch.sigmoid(pre * hc_scale[0] + hc_base[:_HC_MULT]) + _HC_EPS
    post = torch.sigmoid(post * hc_scale[1] + hc_base[_HC_MULT : 2 * _HC_MULT]) * _POST_MULT
    comb = (comb * hc_scale[2] + hc_base[2 * _HC_MULT :]).unflatten(-1, (_HC_MULT, _HC_MULT))
    comb = comb.softmax(dim=-1) + _HC_EPS
    comb = comb / (comb.sum(dim=-2, keepdim=True) + _HC_EPS)
    for _ in range(_SINKHORN_ITERS - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + _HC_EPS)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + _HC_EPS)
    premix = (pre.unsqueeze(-1) * residual).sum(dim=1).bfloat16().float()
    norm = premix * torch.rsqrt(premix.square().mean(dim=-1, keepdim=True) + _RMS_NORM_EPS)
    return post.unsqueeze(-1), comb, (norm * norm_weight).bfloat16()


def _assert_fp32_pre_parity(outputs, inputs):
    post, comb, layer = (tensor.cpu() for tensor in outputs)
    ref_post, ref_comb, ref_layer = _fp32_hc_pre(*inputs)
    # Allow FP32 reduction/exp rounding while keeping the gate checks tighter than HF32.
    torch.testing.assert_close(post, ref_post, rtol=0, atol=2e-6)
    torch.testing.assert_close(comb, ref_comb, rtol=0, atol=2e-6)
    # The Gram fast path estimates RMS from the FP32 premix. The reference uses
    # the BF16-rounded premix for RMS, as in hc_pre_norm_small.py.
    torch.testing.assert_close(layer.float(), ref_layer.float(), rtol=1.6e-2, atol=2e-5)


def _fp32_hc_post(x, residual, post, comb):
    x, residual, post, comb = (tensor.cpu().float() for tensor in (x, residual, post, comb))
    out = x.unsqueeze(1) * post
    for j in range(_HC_MULT):
        out = out + residual[:, j : j + 1] * comb[:, j, :].unsqueeze(-1)
    return out.bfloat16()


def _assert_off_pre_parity(outputs, inputs):
    # Exercise the model's OFF dispatch: Triton for S <= 4, native HcPre for S >= 5.
    layer = SimpleNamespace(
        n=_HC_MULT,
        mhc_sinkhorn_iterations=_SINKHORN_ITERS,
        rms_norm_eps=_HC_NORM_EPS,
        hc_eps=_HC_EPS,
        mhc_post_mult_value=_POST_MULT,
    )
    expected = Glm5NextDecoderLayer.hc_pre(layer, *inputs, norm_eps=_RMS_NORM_EPS)
    torch.testing.assert_close(outputs, expected, rtol=2e-2, atol=2e-2)


def _stock_hc_pre(
    residual: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    post_mult: float = _POST_MULT,
):
    layer_input, post_mix, res_mix = torch.ops._C_ascend.npu_hc_pre_v2(
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        _HC_MULT,
        _SINKHORN_ITERS,
        _HC_NORM_EPS,
        _HC_EPS,
    )
    if post_mult != 2.0:
        post_mix = post_mix * (post_mult / 2.0)
    layer_input = torch_npu.npu_rms_norm(layer_input, norm_weight, epsilon=_RMS_NORM_EPS)[0]
    return post_mix.unsqueeze(-1), res_mix, layer_input


def _stock_hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    return torch.ops._C_ascend.npu_hc_post(
        x.unsqueeze(0),
        residual.unsqueeze(0),
        post.squeeze(-1).unsqueeze(0),
        comb.unsqueeze(0),
    ).squeeze(0)


def _stock_hc_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    post_mult: float = _POST_MULT,
):
    res_out = _stock_hc_post(x, residual, post, comb)
    post_out, comb_out, layer_in = _stock_hc_pre(res_out, hc_fn, hc_scale, hc_base, norm_weight, post_mult=post_mult)
    return res_out, post_out, comb_out, layer_in


@pytest.mark.parametrize("seq_len", range(1, 9))
def test_fused_hc_pre_rmsnorm_eager_parity(seq_len: int):
    device, _ = _require_a3_npu()
    _, residual, _, _, hc_fn, hc_scale, hc_base, norm_weight = _make_inputs(device, seq_len, seed=100 + seq_len)

    owner = torch.nn.Module()
    out = hc_fused_a3.try_fused_hc_pre_rmsnorm(
        owner,
        "_hc_attn_fn_reord",
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        hc_mult=_HC_MULT,
        sinkhorn_iters=_SINKHORN_ITERS,
        hc_norm_eps=_HC_NORM_EPS,
        hc_eps=_HC_EPS,
        rms_norm_eps=_RMS_NORM_EPS,
        post_mult=_POST_MULT,
        enabled=True,
    )
    assert out is not None
    torch.npu.synchronize()
    pre_inputs = (residual, hc_fn, hc_scale, hc_base, norm_weight)
    _assert_fp32_pre_parity(out, pre_inputs)
    _assert_off_pre_parity(out, pre_inputs)


@pytest.mark.parametrize(
    ("seq_len", "cancellation"),
    [(1, False), (2, False), (4, False), (5, False), (8, False), pytest.param(5, True, id="fp32-add-order")],
)
def test_fused_hc_post_pre_rmsnorm_eager_parity(seq_len: int, cancellation: bool):
    device, _ = _require_a3_npu()
    x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight = _make_inputs(device, seq_len, seed=200 + seq_len)

    if cancellation:
        # FP32(1.5 * FP32(2/3)) rounds to 1 before adding -1.
        # A fused multiply-add can leave a nonzero BF16 residual.
        x[0, 0] = -1
        residual[0, :, 0] = 0
        residual[0, 0, 0] = 1.5
        post[0, 0, 0] = 1
        comb[0, 0, 0] = 2 / 3

    ref_res = _stock_hc_post(x, residual, post, comb)

    owner = torch.nn.Module()
    out = hc_fused_a3.try_fused_hc_post_pre_rmsnorm(
        owner,
        "_hc_ffn_fn_reord",
        x,
        residual,
        post,
        comb,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        hc_mult=_HC_MULT,
        sinkhorn_iters=_SINKHORN_ITERS,
        hc_norm_eps=_HC_NORM_EPS,
        hc_eps=_HC_EPS,
        rms_norm_eps=_RMS_NORM_EPS,
        post_mult=_POST_MULT,
        enabled=True,
    )
    assert out is not None
    res_out = out[0]
    torch.npu.synchronize()

    fp32_res = _fp32_hc_post(x, residual, post, comb)
    torch.testing.assert_close(res_out.cpu(), fp32_res, rtol=0, atol=0)
    _assert_fp32_pre_parity(out[1:], (fp32_res, hc_fn, hc_scale, hc_base, norm_weight))
    _assert_off_pre_parity(out[1:], (ref_res, hc_fn, hc_scale, hc_base, norm_weight))
    if cancellation:
        assert ref_res[0, 0, 0].item() == 0
    torch.testing.assert_close(res_out, ref_res, rtol=0, atol=0)


@pytest.mark.parametrize("seq_len", [1, 4, 8])
def test_fused_hc_aclgraph_capture_and_replay(seq_len: int):
    device, _ = _require_a3_npu()
    x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight = _make_inputs(device, seq_len, seed=300 + seq_len)

    owner = torch.nn.Module()
    # Warm device binary and reordered weight cache before capture.
    warm_pre = hc_fused_a3.try_fused_hc_pre_rmsnorm(
        owner,
        "_hc_attn_fn_reord",
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        hc_mult=_HC_MULT,
        sinkhorn_iters=_SINKHORN_ITERS,
        hc_norm_eps=_HC_NORM_EPS,
        hc_eps=_HC_EPS,
        rms_norm_eps=_RMS_NORM_EPS,
        post_mult=_POST_MULT,
        enabled=True,
    )
    assert warm_pre is not None
    torch.npu.synchronize()

    ref_res, ref_post, ref_comb, ref_layer = _stock_hc_post_pre(
        x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight
    )
    ref_pre_post, ref_pre_comb, ref_pre_layer = _stock_hc_pre(residual, hc_fn, hc_scale, hc_base, norm_weight)

    x_buf = x.clone()
    res_buf = residual.clone()
    post_buf = post.clone()
    comb_buf = comb.clone()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        cap_pre = hc_fused_a3.try_fused_hc_pre_rmsnorm(
            owner,
            "_hc_attn_fn_reord",
            res_buf,
            hc_fn,
            hc_scale,
            hc_base,
            norm_weight,
            hc_mult=_HC_MULT,
            sinkhorn_iters=_SINKHORN_ITERS,
            hc_norm_eps=_HC_NORM_EPS,
            hc_eps=_HC_EPS,
            rms_norm_eps=_RMS_NORM_EPS,
            post_mult=_POST_MULT,
            enabled=True,
        )
        cap_post_pre = hc_fused_a3.try_fused_hc_post_pre_rmsnorm(
            owner,
            "_hc_attn_fn_reord",
            x_buf,
            res_buf,
            post_buf,
            comb_buf,
            hc_fn,
            hc_scale,
            hc_base,
            norm_weight,
            hc_mult=_HC_MULT,
            sinkhorn_iters=_SINKHORN_ITERS,
            hc_norm_eps=_HC_NORM_EPS,
            hc_eps=_HC_EPS,
            rms_norm_eps=_RMS_NORM_EPS,
            post_mult=_POST_MULT,
            enabled=True,
        )
    assert cap_pre is not None and cap_post_pre is not None

    graph.replay()
    torch.npu.synchronize()

    torch.testing.assert_close(cap_pre[0].float(), ref_pre_post.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cap_pre[1].float(), ref_pre_comb.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cap_pre[2].float(), ref_pre_layer.float(), rtol=2e-2, atol=2e-2)

    torch.testing.assert_close(cap_post_pre[0], ref_res, rtol=0, atol=0)
    torch.testing.assert_close(cap_post_pre[1].float(), ref_post.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cap_post_pre[2].float(), ref_comb.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cap_post_pre[3].float(), ref_layer.float(), rtol=2e-2, atol=2e-2)


def _call_cpp_pre(residual, fn_reord, hc_scale, hc_base, norm_weight, workspace, block_num):
    return torch.ops._C_ascend.glm5next_fused_hc_pre_rmsnorm(
        residual,
        fn_reord,
        hc_scale,
        hc_base,
        norm_weight,
        workspace,
        _SINKHORN_ITERS,
        _HC_NORM_EPS,
        _HC_EPS,
        _RMS_NORM_EPS,
        _POST_MULT,
        block_num,
    )


def _constant_stream_inputs(device, streams):
    residual = torch.tensor(streams, device=device, dtype=torch.bfloat16)
    residual = residual.unsqueeze(-1).expand(-1, -1, _HIDDEN_D).contiguous()
    hc_fn = torch.zeros((_M_MIX, _HC_MULT * _HIDDEN_D), device=device, dtype=torch.float32)
    hc_scale = torch.ones(3, device=device, dtype=torch.float32)
    hc_base = torch.zeros(_M_MIX, device=device, dtype=torch.float32)
    norm_weight = torch.full((_HIDDEN_D,), 1.5, device=device, dtype=torch.bfloat16)
    return residual, hc_fn, hc_scale, hc_base, norm_weight


def _direct_constant_stream_layer_out(inputs, block_num):
    residual, hc_fn, hc_scale, hc_base, norm_weight = inputs
    ws = torch.empty(hc_fused_a3._WORKSPACE_FLOATS, dtype=torch.float32, device=residual.device)
    _, _, layer_out = _call_cpp_pre(
        residual,
        hc_fused_a3.reorder_hc_fn(hc_fn),
        hc_scale,
        hc_base,
        norm_weight,
        ws,
        block_num,
    )
    assert layer_out is not None
    return layer_out.cpu()


def test_fused_hc_projection_preserves_fp32_weight_bits_at_s5():
    device, _ = _require_a3_npu()
    inputs = _constant_stream_inputs(device, [[1.0] * _HC_MULT] * 5)
    residual, hc_fn, hc_scale, hc_base, norm_weight = inputs
    # The first post gate projects these two weights against ones.
    # HF32 truncates 1 + 2^-12 to 1, turning the FP32 dot of 2^-12 into zero.
    hc_fn[_HC_MULT, 0] = 1 + 2**-12
    hc_fn[_HC_MULT, 1] = -1
    hc_scale[1] = 32
    ws = torch.empty(hc_fused_a3._WORKSPACE_FLOATS, dtype=torch.float32, device=device)
    blocks = hc_fused_a3._get_launch_blocks(device.index, capturing=False)
    post, comb, layer = _call_cpp_pre(
        residual,
        hc_fused_a3.reorder_hc_fn(hc_fn),
        hc_scale,
        hc_base,
        norm_weight,
        ws,
        blocks,
    )
    assert post is not None and comb is not None and layer is not None
    _assert_fp32_pre_parity((post.unsqueeze(-1), comb, layer), inputs)
    hf32_post, _, _ = _stock_hc_pre(*inputs)
    torch.testing.assert_close(hf32_post[:, 0, 0], torch.ones_like(hf32_post[:, 0, 0]), rtol=0, atol=2e-6)
    assert torch.all(post[:, 0] - hf32_post[:, 0, 0] > 1e-3)


def test_fused_hc_gram_bf16_rounding_boundary():
    device, _ = _require_a3_npu()
    inputs = _constant_stream_inputs(device, [[1.0, 1 / 256, 0.0, 0.0]])
    blocks = hc_fused_a3._get_launch_blocks(device.index, capturing=False)
    layer_out = _direct_constant_stream_layer_out(inputs, blocks)
    _, _, ref_layer = _stock_hc_pre(*inputs)
    ref_layer = ref_layer.cpu()

    # Stock squares the BF16-rounded premix for RMSNorm. The one-SyncAll Gram
    # path uses the FP32 premix mean square, with a 1-2 BF16 ULP output budget.
    # All values are near +1.5, so the distance between positive BF16 encodings
    # directly measures their ULP difference.
    torch.testing.assert_close(ref_layer, torch.full_like(ref_layer, 1.5), rtol=0, atol=0)
    ulps = (layer_out.view(torch.int16).int() - ref_layer.view(torch.int16).int()).abs()
    assert ulps.max().item() <= 2


@pytest.mark.parametrize("block_num", [32, 40])
def test_fused_hc_second_syncall_on_cancellation(block_num):
    device, core_count = _require_a3_npu()
    if block_num > core_count:
        pytest.skip("40 AIV cores required for the helper-block launch")
    # Equal pre coefficients give q/qDiag = (256 - 255)^2 / (256^2 + 255^2)
    # for token 0, below kGramSafeRatio. Token 1 is the rounding-boundary probe:
    # its RMSNorm also uses the BF16-rounded premix when token 0 forces SyncAll #2.
    inputs = _constant_stream_inputs(device, [[256.0, -255.0, 0.0, 0.0], [1.0, 1 / 256, 0.0, 0.0]])
    layer_out = _direct_constant_stream_layer_out(inputs, block_num)
    _, _, ref_layer = _stock_hc_pre(*inputs)

    torch.testing.assert_close(layer_out, ref_layer.cpu(), rtol=0, atol=0)


def test_fused_hc_cpp_fallback_guards():
    device, _ = _require_a3_npu()
    x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight = _make_inputs(device, 2, seed=400)
    fn_reord = hc_fused_a3.reorder_hc_fn(hc_fn)
    ws = torch.empty(hc_fused_a3._WORKSPACE_FLOATS, dtype=torch.float32, device=device)
    blocks = hc_fused_a3._get_launch_blocks(device.index, capturing=False)

    _, res9, _, _, _, _, _, _ = _make_inputs(device, 9, seed=409)
    res_strided = residual.transpose(1, 2).contiguous().transpose(1, 2)
    ws_big = torch.empty(hc_fused_a3._WORKSPACE_FLOATS + 16, dtype=torch.float32, device=device)
    cases = [
        (residual, hc_base, ws, 16),
        (residual, ws[:_M_MIX], ws, blocks),
        (residual, hc_base, ws_big[1:], blocks),
        (res_strided, hc_base, ws, blocks),
        (residual, hc_base, torch.empty_like(ws, requires_grad=True), blocks),
        (res9, hc_base, ws, blocks),
    ]
    if blocks == 32:
        cases.append((residual, hc_base, ws, 40))
    for res, base, workspace, width in cases:
        assert _call_cpp_pre(res, fn_reord, hc_scale, base, norm_weight, workspace, width) == (None,) * 3

    op_post_pre = torch.ops._C_ascend.glm5next_fused_hc_post_pre_rmsnorm

    def call_post_pre(width):
        return op_post_pre(
            -x,
            residual,
            post.view(2, _HC_MULT),
            comb,
            fn_reord,
            hc_scale,
            hc_base,
            norm_weight,
            ws,
            _SINKHORN_ITERS,
            _HC_NORM_EPS,
            _HC_EPS,
            _RMS_NORM_EPS,
            _POST_MULT,
            width,
        )

    if blocks == 32:
        assert call_post_pre(40) == (None,) * 4
    # Unary minus materializes a valid contiguous BF16 tensor.
    out = call_post_pre(blocks)
    assert all(t is not None for t in out)
    ref = _stock_hc_post_pre(-x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight)
    torch.testing.assert_close(out[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(out[1].unsqueeze(-1), ref[1], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out[2:], ref[2:], rtol=2e-2, atol=2e-2)
