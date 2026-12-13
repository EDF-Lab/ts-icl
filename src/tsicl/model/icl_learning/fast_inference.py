"""Inference path of the ICL head (cov_mode="rows") without its redundant or unused work.

Same arithmetic as `ICLearningCrossAttn._icl_predictions_rows` with the split mask, minus:
  1. `norm1` once per block (the reference applies it 3 times to the same tensor, for q, k and v), packed
     projections;
  2. one attention call per block: the context and the horizon queries read the same keys (the context), the
     reference makes two calls and two output projections;
  3. the RoPE cos / sin computed once per forward (the reference recomputes them for q and k in every block), the
     rotation with a sign-folded sin instead of `rotate_half`'s stack and negation (same products, same sums);
  4. no key / value projection on the horizon tokens (never read);
  5. last block: only the target row's horizon queries (attention, output projection, FFN, final norm, decoder).
     The context tokens and the covariate rows of the last block feed nothing that is decoded.
Used only for inference (no autograd, eval mode), with the dense attention of every block (pattern "S"), pre-norm
blocks and RoPE positions: anything else keeps the reference path. Forecasts equal the reference to the last bit on
the CPU in fp32 for univariate inputs, to ~1e-6 with covariates (different but equivalent matmul shapes).
Off with TSICL_FAST_HEAD=0, or `head.fast_inference = False`.

The reference path is also kept (`fast_rows_ok`) when:
  - in-layer chunking is on (`chunk_tokens`, set by `TSICL._run_batches` for a unit above the token budget): only
    the reference path runs in chunks, and this path would run the whole unit at once (the memory the chunking
    bounds);
  - hooks are attached to the blocks or the decoder (feature extraction, `tsicl.classification`): the hooks pool the
    context tokens of every block, which this path neither passes through the blocks' `forward` nor computes in the
    last block;
  - the rotary embedding uses xpos or rotates part of the head dimension only (`rope_tables` does neither).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor

from .layers import MultiheadAttention


def fast_rows_ok(head, target_rows, return_hidden: bool, pos) -> bool:
    """Whether the inference path applies to this call of `head` (an ICLearningCrossAttn)."""
    if os.environ.get("TSICL_FAST_HEAD", "1") == "0" or not getattr(head, "fast_inference", True):
        return False
    if head.training or torch.is_grad_enabled() or target_rows is not None or return_hidden or pos is None:
        return False
    if not head.norm_first or not head.tf_icl.use_rope:
        return False
    if getattr(head, "chunk_tokens", None) is not None:         # in-layer chunking: the reference path chunks
        return False
    blocks = head.tf_icl.blocks
    if any(_hooked(m) for m in (*blocks, head.decoder)):       # feature extraction hooks
        return False
    rope = head.tf_icl.rope
    head_dim = blocks[0].attn.embed_dim // blocks[0].attn.num_heads
    if getattr(rope, "use_xpos", False) or 2 * rope.freqs.numel() != head_dim:
        return False
    return all(type(b.attn) is MultiheadAttention and b.norm_first for b in blocks)


def _hooked(module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def rope_tables(rope, pos: Tensor) -> tuple[Tensor, Tensor]:
    """pos (N, T) -> cos and signed sin, each (N, 1, T, head_dim), as `RotaryEmbedding.rotate_queries_or_keys`."""
    freqs = rope.forward(pos / rope.interpolate_factor, seq_len=None).unsqueeze(1)
    cos, sin = freqs.cos(), freqs.sin()
    sign = torch.ones(freqs.shape[-1], dtype=sin.dtype, device=sin.device)
    sign[0::2] = -1.0
    return cos, sin * sign


def rotate(t: Tensor, cos: Tensor, sin_s: Tensor) -> Tensor:
    """t * cos + rotate_half(t) * sin, with rotate_half(t)[2i] = -t[2i+1] and [2i+1] = t[2i] (apply_rotary_emb)."""
    sw = t.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    return (t * cos * 1.0 + sw * sin_s * 1.0).type(t.dtype)


def split_block(blk, x: Tensor, cut: int, cs: tuple[Tensor, Tensor], last: bool = False) -> Tensor:
    """One pre-norm block with the split mask `cut`, x (N, T, D). last: the horizon only, (N, T - cut, D)."""
    a = blk.attn
    N, _, D = x.shape
    nh = a.num_heads
    hd = D // nh
    h = blk.norm1(x)
    w, b = a.in_proj_weight, a.in_proj_bias
    wq, wkv = w[:D], w[D:]
    bq, bkv = (None, None) if b is None else (b[:D], b[D:])
    cos, sin_s = cs
    k, v = F.linear(h[:, :cut], wkv, bkv).view(N, cut, 2, nh, hd).permute(2, 0, 3, 1, 4)   # (N, nh, cut, hd)
    k = rotate(k, cos[..., :cut, :], sin_s[..., :cut, :])
    if last:
        hq, xq, sl = h[:, cut:], x[:, cut:], slice(cut, None)
    else:
        hq, xq, sl = h, x, slice(None)
    Tq = hq.shape[1]
    q = rotate(F.linear(hq, wq, bq).view(N, Tq, nh, hd).transpose(1, 2), cos[..., sl, :], sin_s[..., sl, :])
    o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(N, Tq, D)
    y = xq + F.linear(o, a.out_proj.weight, a.out_proj.bias)
    return y + blk._ff_block(blk.norm2(y))


def fast_rows_forward(head, X: Tensor, pos: Tensor, cut: int) -> Tensor:
    """X (B, K, T, D) the rows after their value tokens, pos (B, T, 1). Returns (B, T, out_dim) with the decoded
    horizon of the target row (zeros on the context, which the caller drops)."""
    bs, K, T, D = X.shape
    cs = rope_tables(head.tf_icl.rope, pos.squeeze(-1))                    # (bs, 1, T, hd) each
    cs_k = tuple(c.repeat_interleave(K, 0) for c in cs) if K > 1 else cs
    blocks = head.tf_icl.blocks
    out = None
    for i, (block, ln, va) in enumerate(zip(blocks, head.var_norm, head.var_attn)):
        if K > 1:   # attention across the variables, at every time step (needed on every token: keys of the time attention)
            Z = X.permute(0, 2, 1, 3).reshape(bs * T, K, D)
            Z = Z + va(ln(Z))
            X = Z.view(bs, T, K, D).permute(0, 2, 1, 3)
        if i < len(blocks) - 1:
            X = split_block(block, X.reshape(bs * K, T, D), cut, cs_k).view(bs, K, T, D)
        else:
            out = split_block(block, X[:, 0], cut, cs, last=True)          # (bs, T - cut, D), target row only
    dec = head.decoder(head.ln(out))
    full = dec.new_zeros(bs, T, dec.shape[-1])
    full[:, cut:] = dec
    return full
