"""MLX backend of the C'' ICL head for Apple silicon (after the MLX runtime of t0).

`TSICL(backend="mlx")` runs the encoder and the value tokens in torch on the CPU, then the head's blocks (variable
attention + time attention + FFN), its final norm and its decoder in MLX on the Apple GPU, with the shortcuts of
`fast_inference.py` (one attention call per block, RoPE tables once, last block on the target row's horizon only).
Weights are converted once; one compiled MLX graph per (cut, number of rows), shapes retraced by MLX.

dtype "float32" (default): forecasts equal the torch path to ~1e-5 (Apple GPU arithmetic), WQL identical on FORCE
load (24 windows). "float16": about 15-20 % faster again, +0.15 % WQL on the same windows.
Requires MLX: `pip install 'tsicl[mlx]'` (Apple silicon, macOS >= 13.5).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .fast_inference import rope_tables

try:
    import mlx.core as mx
    import mlx.nn as mnn
except ImportError:          # the torch backend does not need it
    mx = mnn = None

MLX_DTYPES = ("float32", "float16", "bfloat16")


def _lin(x, w, b):
    return x @ w if b is None else x @ w + b


class MLXRowsHead:
    """The time blocks + final norm + decoder of an ICLearningCrossAttn (cov_mode="rows") in MLX."""

    def __init__(self, head, dtype: str = "float32", compile: bool = True):
        if mx is None:
            raise ImportError("backend='mlx' needs MLX (Apple silicon): pip install 'tsicl[mlx]'")
        if dtype not in MLX_DTYPES:
            raise ValueError(f"mlx_dtype should be one of {MLX_DTYPES}, received {dtype!r}")
        self.dt = getattr(mx, dtype)
        self.compile = compile
        a = lambda t: None if t is None else mx.array(t.detach().float().cpu().numpy(), dtype=self.dt)
        self.nh = head.tf_icl.blocks[0].attn.num_heads
        self.blocks = []
        for i, blk in enumerate(head.tf_icl.blocks):
            at, D = blk.attn, blk.attn.embed_dim
            w, b = at.in_proj_weight, at.in_proj_bias
            p = {"n1": (a(blk.norm1.weight), a(blk.norm1.bias), blk.norm1.eps),
                 "wq": a(w[:D].T), "bq": a(None if b is None else b[:D]),
                 "wkv": a(w[D:].T), "bkv": a(None if b is None else b[D:]),
                 "wo": a(at.out_proj.weight.T), "bo": a(at.out_proj.bias),
                 "n2": (a(blk.norm2.weight), a(blk.norm2.bias), blk.norm2.eps),
                 "w1": a(blk.linear1.weight.T), "b1": a(blk.linear1.bias),
                 "w2": a(blk.linear2.weight.T), "b2": a(blk.linear2.bias)}
            if hasattr(head, "var_attn"):
                va, ln = head.var_attn[i], head.var_norm[i]
                p.update(vn=(a(ln.weight), a(ln.bias), ln.eps), vnh=va.nhead,
                         vwin=a(va.in_proj.weight.T), vbin=a(va.in_proj.bias),
                         vwo=a(va.out_proj.weight.T), vbo=a(va.out_proj.bias))
            self.blocks.append(p)
        self.ln = (a(head.ln.weight), a(head.ln.bias), head.ln.eps)
        d0, d2 = head.decoder[0], head.decoder[2]
        self.dec = (a(d0.weight.T), a(d0.bias), a(d2.weight.T), a(d2.bias))
        self._fns: dict = {}

    @staticmethod
    def _rot(t, cos, sin_s):
        sh = t.shape
        sw = t.reshape(*sh[:-1], sh[-1] // 2, 2)[..., ::-1].reshape(sh)
        return t * cos + sw * sin_s

    def _var(self, p, Z):
        N, K, D = Z.shape
        nh = p["vnh"]; hd = D // nh
        z = mx.fast.layer_norm(Z, *p["vn"])
        qkv = _lin(z, p["vwin"], p["vbin"]).reshape(N, K, 3, nh, hd).transpose(2, 0, 3, 1, 4)
        o = mx.fast.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=hd ** -0.5)
        return Z + _lin(o.transpose(0, 2, 1, 3).reshape(N, K, D), p["vwo"], p["vbo"])

    def _block(self, p, x, cut, cos, sin_s, last):
        N, _, D = x.shape
        nh = self.nh; hd = D // nh
        h = mx.fast.layer_norm(x, *p["n1"])
        kv = _lin(h[:, :cut], p["wkv"], p["bkv"]).reshape(N, cut, 2, nh, hd).transpose(2, 0, 3, 1, 4)
        k = self._rot(kv[0], cos[..., :cut, :], sin_s[..., :cut, :])
        if last:
            hq, xq, cq, sq = h[:, cut:], x[:, cut:], cos[..., cut:, :], sin_s[..., cut:, :]
        else:
            hq, xq, cq, sq = h, x, cos, sin_s
        Tq = hq.shape[1]
        q = self._rot(_lin(hq, p["wq"], p["bq"]).reshape(N, Tq, nh, hd).transpose(0, 2, 1, 3), cq, sq)
        o = mx.fast.scaled_dot_product_attention(q, k, kv[1], scale=hd ** -0.5)
        y = xq + _lin(o.transpose(0, 2, 1, 3).reshape(N, Tq, D), p["wo"], p["bo"])
        f = _lin(mnn.gelu(_lin(mx.fast.layer_norm(y, *p["n2"]), p["w1"], p["b1"])), p["w2"], p["b2"])
        return y + f

    def _graph(self, cut: int, K: int):
        def forward(X, cos, sin_s):
            bs, _, T, D = X.shape
            cos_k, sin_k = (mx.repeat(cos, K, axis=0), mx.repeat(sin_s, K, axis=0)) if K > 1 else (cos, sin_s)
            nb = len(self.blocks)
            out = None
            for i, p in enumerate(self.blocks):
                if K > 1:
                    Z = self._var(p, X.transpose(0, 2, 1, 3).reshape(bs * T, K, D))
                    X = Z.reshape(bs, T, K, D).transpose(0, 2, 1, 3)
                if i < nb - 1:
                    X = self._block(p, X.reshape(bs * K, T, D), cut, cos_k, sin_k, False).reshape(bs, K, T, D)
                else:
                    out = self._block(p, X[:, 0], cut, cos, sin_s, True)
            w0, b0, w2, b2 = self.dec
            return _lin(mnn.gelu(_lin(mx.fast.layer_norm(out, *self.ln), w0, b0)), w2, b2)
        return mx.compile(forward) if self.compile else forward

    def __call__(self, head, X: Tensor, pos: Tensor, cut: int) -> Tensor:
        bs, K, T, _ = X.shape
        if K > 1 and "vwin" not in self.blocks[0]:
            raise ValueError("covariate rows given to a head without variable attention")
        cos, sin_s = rope_tables(head.tf_icl.rope, pos.squeeze(-1))
        fn = self._fns.get((cut, K))
        if fn is None:
            fn = self._fns[(cut, K)] = self._graph(cut, K)
        to_mx = lambda t: mx.array(t.detach().float().cpu().numpy(), dtype=self.dt)
        out = fn(to_mx(X), to_mx(cos), to_mx(sin_s))
        mx.eval(out)
        dec = torch.from_numpy(np.array(out.astype(mx.float32))).to(X.device)
        full = dec.new_zeros(bs, T, dec.shape[-1])
        full[:, cut:] = dec
        return full


def install_mlx(network: torch.nn.Module, dtype: str = "float32", compile: bool = True) -> bool:
    """Attach the MLX head to a TSICLNetwork whose head is C'' (rows); returns whether it was attached."""
    head = getattr(network, "tf_icl", None)
    if head is None or getattr(head, "cov_mode", None) != "rows":
        return False
    head._mlx_head = MLXRowsHead(head, dtype, compile)
    return True
