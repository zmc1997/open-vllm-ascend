"""Small-row n=4 HcPre + RMSNorm for Ascend; reference candidate only.

The intermediate premix is rounded to BF16 before RMSNorm, like native ops.
No cache, scheduling, collective, or padding-writeback behavior is changed.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, P, K: tl.constexpr, SPLITS: tl.constexpr,
             BK: tl.constexpr, BG: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    part = tl.program_id(2)
    k = part * BK + tl.arange(0, BK)
    g = group * BG + tl.arange(0, BG)
    x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
    w = tl.load(W + g[:, None] * K + k[None, :], (g[:, None] < 24) & (k[None, :] < K), 0)
    dot = tl.sum(w * x[None, :], 1)
    tl.store(P + (row * 25 + g) * SPLITS + part, dot, g < 24)
    if group == 0:
        tl.store(P + (row * 25 + 24) * SPLITS + part, tl.sum(x * x, 0))


@triton.jit
def _mix(P, SCALE, BASE, PRE, POST, COMB, K: tl.constexpr,
         SPLITS: tl.constexpr, BS: tl.constexpr, ITERS: tl.constexpr,
         EPS: tl.constexpr, HC_EPS: tl.constexpr, POST_MULT: tl.constexpr):
    row = tl.program_id(0)
    g = tl.arange(0, 32)
    s = tl.arange(0, BS)
    partial = tl.load(P + (row * 25 + g[:, None]) * SPLITS + s[None, :],
                      (g[:, None] < 25) & (s[None, :] < SPLITS), 0)
    dots = tl.sum(partial, 1)
    square = tl.sum(tl.where(g == 24, dots, 0), 0)
    inv = 1.0 / tl.sqrt(square / K + EPS)
    n = tl.arange(0, 4)
    # Preserve native operation order: dot * inv, then scale, then bias.
    pre_dot = tl.sum(tl.where(g[None, :] == n[:, None], dots[None, :], 0), 1)
    post_dot = tl.sum(tl.where(g[None, :] == (n[:, None] + 4), dots[None, :], 0), 1)
    pre_z = (pre_dot * inv) * tl.load(SCALE) + tl.load(BASE + n)
    post_z = (post_dot * inv) * tl.load(SCALE + 1) + tl.load(BASE + n + 4)
    pre = 1.0 / (1.0 + tl.exp(-pre_z)) + HC_EPS
    post = (1.0 / (1.0 + tl.exp(-post_z))) * POST_MULT
    tl.store(PRE + row * 4 + n, pre)
    tl.store(POST + row * 4 + n, post)
    gate = 8 + n[:, None] * 4 + n[None, :]
    # Direct reduction of the 16 comb gates avoids a dynamic gather on Ascend.
    p = tl.load(P + (row * 25 + gate[:, :, None]) * SPLITS + s[None, None, :],
                s[None, None, :] < SPLITS, 0)
    z = (tl.sum(p, 2) * inv) * tl.load(SCALE + 2) + tl.load(BASE + gate)
    c = tl.exp(z - tl.max(z, 1)[:, None])
    c = c / tl.sum(c, 1)[:, None] + HC_EPS
    c = c / (tl.sum(c, 0)[None, :] + HC_EPS)
    for _ in range(ITERS - 1):
        c = c / (tl.sum(c, 1)[:, None] + HC_EPS)
        c = c / (tl.sum(c, 0)[None, :] + HC_EPS)
    tl.store(COMB + row * 16 + n[:, None] * 4 + n[None, :], c)


@triton.jit
def _premix_norm(X, PRE, GAMMA, OUT, D: tl.constexpr, BD: tl.constexpr,
                 NORM_EPS: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BD)
    p0 = tl.load(PRE + row * 4)
    y = tl.load(X + row * 4 * D + d, d < D, 0).to(tl.float32) * p0
    for n in tl.static_range(1, 4):
        x = tl.load(X + (row * 4 + n) * D + d, d < D, 0).to(tl.float32)
        y = tl.fma(x, tl.load(PRE + row * 4 + n), y)
    # Native HcPre materializes BF16 before the subsequent native RMSNorm.
    y = y.to(OUT.dtype.element_ty).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(y * y, 0) / D + NORM_EPS)
    w = tl.load(GAMMA + d, d < D, 0).to(tl.float32)
    tl.store(OUT + row * D + d, (y * inv) * w, d < D)


def hc_pre_norm(x, fn, scale, base, gamma, iters=20, eps=1e-6,
                hc_eps=1e-6, norm_eps=1e-6, post_mult=2.0):
    b, n, d = x.shape
    assert n == 4 and d == 4096 and 0 < b <= 4
    assert x.dtype == torch.bfloat16 and fn.dtype == torch.float32
    assert x.is_contiguous() and fn.is_contiguous() and gamma.is_contiguous()
    k, bk, bg = n * d, 1024, 4
    splits = triton.cdiv(k, bk)
    partial = torch.empty((b, 25, splits), device=x.device, dtype=torch.float32)
    pre = torch.empty((b, 4), device=x.device, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((b, 4, 4), device=x.device, dtype=torch.float32)
    out = torch.empty((b, d), device=x.device, dtype=x.dtype)
    _project[(b, triton.cdiv(24, bg), splits)](x, fn, partial, k, splits, bk, bg,
                                                     enable_fp_fusion=False)
    _mix[(b,)](partial, scale, base, pre, post, comb, k, splits,
               triton.next_power_of_2(splits), iters, eps, hc_eps, post_mult,
               enable_fp_fusion=False)
    _premix_norm[(b,)](x, pre, gamma, out, d, triton.next_power_of_2(d), norm_eps,
                       enable_fp_fusion=False)
    return out, post, comb


class ModelNew(torch.nn.Module):
    def forward(self, x, fn, scale, base, gamma, iters=20, eps=1e-6,
                hc_eps=1e-6, norm_eps=1e-6, post_mult=2.0):
        return hc_pre_norm(x, fn, scale, base, gamma, iters, eps, hc_eps, norm_eps, post_mult)
