from typing import Optional

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import default
from .utils import GEGLU


_SDPA_MAX_BATCH = 32_768


def sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0
) -> torch.Tensor:
    """`scaled_dot_product_attention`, split along the batch when it exceeds the CUDA grid cap."""

    batch = q.shape[0]
    if batch <= _SDPA_MAX_BATCH:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)

    out = []
    for start in range(0, batch, _SDPA_MAX_BATCH):
        stop = start + _SDPA_MAX_BATCH
        # the mask may be broadcast along the batch (size 1), in which case it is shared:
        mask = attn_mask
        if mask is not None and mask.shape[0] == batch:
            mask = mask[start:stop]
        out.append(
            F.scaled_dot_product_attention(
                q[start:stop], k[start:stop], v[start:stop],
                attn_mask=mask, dropout_p=dropout_p
            )
        )
    return torch.cat(out, dim=0)





class FeedForward(nn.Module):
    """ A two-layer MLP with GeLU or Gated GeLU intermediate activation."""

    def __init__(
        self,
        dim: int,
        mult: int = 4,
        use_geglu: bool = False
    ) -> None:
        """
        A two-layer MLP with GeLU or Gated GeLU intermediate activation.

        Args:
            dim (int): input and output dim
            mult (int): multiplicative factor for the hidden layer dim
            use_geglu (bool): True if Gated GELU activation, False if GeLU act
        """

        super().__init__()
        if use_geglu:
            self.net = nn.Sequential(
                nn.Linear(dim, dim * mult * 2),
                GEGLU(),
                nn.Linear(dim * mult, dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(dim, dim * mult),
                nn.GELU(),
                nn.Linear(dim * mult, dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttention(nn.Module):
    """ An implementation of multi-head cross-attention with arbitrary q, k, v."""

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        value_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.,
        headwise_attn_output_gate: bool = False
    ) -> None:
        """
        Multi-head cross-attention with arbitrary q, k, v.

        Linear projection to Q and K, V -> one-layer attention -> feedforward.

        Args:
            query_dim (int): input dim of the query
            key_dim (int): input dim of the key
            value_dim (int): input dim of the values
            heads (int): number of heads
            dim_head (int): dim of one attention head
            dropout (float): dropout frac
        """

        super().__init__()
        
        inner_dim      = dim_head * heads
        self.heads     = heads
        self.inner_dim = inner_dim
        self.gating    = headwise_attn_output_gate

        # input projectors:
        to_q_out_dim = inner_dim + int(heads * self.gating)
        self.to_q   = nn.Linear(query_dim, to_q_out_dim, bias=False)
        self.to_k   = nn.Linear(key_dim, inner_dim, bias=False)
        self.to_v   = nn.Linear(value_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        # attention and residual connection dropouts:
        self.attn_drop  = nn.Dropout(dropout, inplace=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        h = self.heads

        q = self.to_q(x)    # (bs, seq_len, d_model) with d_model = n_heads x dim_head
        if self.gating:
            q, gate_scores = torch.split(q, [self.inner_dim, self.heads], dim=-1)
            gate_scores    = rearrange(gate_scores, 'b n h -> b n h 1')

        # context = default(context, x)
        k = self.to_k(k)    # (bs, seq_len_kv, d_model)
        v = self.to_v(v)    # (bs, seq_len_kv, d_model)

        # sort per head:
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        # compute dot-product attention:
        has_observations = None
        if mask is not None:
            # EDF-Lab/ts-icl PR #24 / issue #8 (reported by @lenzone91): a row with no valid
            # observations must output exact 0.0 (suppressing `to_out.bias` as well).
            has_observations = mask.bool().flatten(1).any(dim=-1).view(-1, 1, 1)
        out = sdpa(q, k, v, attn_mask=mask) # (bs n_heads seq_len dim_head)

        if self.gating:
            out = out.transpose(1,2) # (bs, seq_len, n_heads, dim_head)
            out = out * torch.sigmoid( gate_scores )            # (bs, seq_len, n_heads, dim_head)
            out = rearrange(out, "b n h d -> b n (h d)")        # (bs, seq_len, d_model)
        else:
            out = rearrange(out, "b h n d -> b n (h d)", h=h) # (bs, seq_len, d_model)

        out = self.resid_drop(self.to_out(out))    # (bs, seq_len, query_dim)
        if has_observations is not None:
            out = out.masked_fill(~has_observations, 0.0)
        return out


class MultiScaleAttention(nn.Module):
    """
    Multi-head multi-scale (queries at different frequency bandwidths) self-attention,
    or cross-attention if context is provided for KV tensors.
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.,
        headwise_attn_output_gate: bool = False
    ) -> None:
        """
        Multi-head multi-scale (queries at different frequency bandwidths) self-attention,
        or cross-attention if context is provided for KV tensors.

        Linear projection to Q and K, V (jointly from context) -> one-layer attention -> feedforward.

        Args:
            query_dim (int): input dim of the query
            context_dim (int): input dim of the context, defaults to `query_dim`
            out_dim (int): dim of the output, defaults to `query_dim`
            heads (int): number of attention heads
            dim_head (int): dim of attention head
            dropout (float): attention and ff dropout        
        """
        
        super().__init__()

        inner_dim   = dim_head * heads
        self.heads  = heads
        self.inner_dim = inner_dim
        self.gating    = headwise_attn_output_gate

        # input projectors:
        to_q_out_dim = inner_dim + int(heads * self.gating)
        self.to_q   = nn.Linear(query_dim, to_q_out_dim, bias=False)
        self.to_kv  = nn.Linear(default(context_dim, query_dim), inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, default(out_dim, query_dim))

        # attention and residual connection dropouts:
        self.attn_drop  = nn.Dropout(dropout, inplace=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        
        h = self.heads

        # get query:
        q = self.to_q(x)    # (bs, seq_len, num_bandwidth, d_model)
        if self.gating:
            q, gate_scores = torch.split(q, [self.inner_dim, self.heads], dim=-1)
            gate_scores    = rearrange(gate_scores, 'b n s h -> b n s h 1')

        # get kv:
        context = default(context, x)
        k, v    = self.to_kv(context).chunk(2, dim=-1)  # (bs, seq_len_kv, d_model)

        k, v = map(lambda t: rearrange(t, "b n (h d) -> b 1 h n d", h=h), (k, v))

        # the s stands for scale as we have queries at different frequency bandwidths:
        q = rearrange(q, "b n s (h d) -> b s h n d", h=h) # (bs, num_bandwidth, n_heads, seq_len, dim_head)
        
        # compute dot-product attention:
        out = sdpa(q, k, v, attn_mask=mask) # (bs, num_bandwidths, n_heads, seq_len, dim_head)

        # end of attention product:
        if self.gating:
            # b s h n d --> b n s h d 
            out = rearrange(out, "b s h n d -> b n s h d")      # (bs, seq_len, num_bandwidths, n_heads, dim_head)
            out = out * torch.sigmoid( gate_scores )            # (bs, seq_len, num_bandwidths, n_heads, dim_head)
            out = rearrange(out, "b n s h d -> b n s (h d)")    # (bs, seq_len, num_bandwidths, d_model)
        else:
            out = rearrange(out, "b s h n d -> b n s (h d)", h=h) # (bs, seq_len, d_model)

        return self.resid_drop(self.to_out(out)) # (bs, seq_len, num_bandwidth, dim_query)


class Attention(nn.Module):
    """ Multi-head self-attention, or cross-attention if context is provided for KV tensors."""

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.,
        headwise_attn_output_gate: bool = False
    ) -> None:
        """
        Multi-head self-attention or cross-attention if context is provided for KV tensors.
        
        Linear projection to Q and K, V (jointly from context) -> one-layer attention -> feedforward.

        Args:
            query_dim (int): input dim of the query
            context_dim (int): input dim of the context, defaults to `query_dim`
            out_dim (int): dim of the output, defaults to `query_dim`
            heads (int): number of attention heads
            dim_head (int): dim of attention head
            dropout (float): attention and ff dropout  
        """
        
        super().__init__()

        inner_dim      = dim_head * heads
        self.heads     = heads
        self.inner_dim = inner_dim
        self.gating    = headwise_attn_output_gate

        # input projectors:
        to_q_out_dim = inner_dim + int(heads * self.gating)
        self.to_q   = nn.Linear(query_dim, to_q_out_dim, bias=False)
        self.to_kv  = nn.Linear(default(context_dim, query_dim), inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, default(out_dim, query_dim))

        # attention and residual connection dropouts:
        self.attn_drop = nn.Dropout(dropout, inplace=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        
        h = self.heads

        # get query:
        q = self.to_q(x)    # (bs, seq_len, d_model)
        if self.gating:
            q, gate_scores = torch.split(q, [self.inner_dim, self.heads], dim=-1)
            gate_scores    = rearrange(gate_scores, 'b n h -> b n h 1')

        # get k,v:
        context = default(context, x)                   # (bs, seq_len_kv, d_kv)
        k, v    = self.to_kv(context).chunk(2, dim=-1)  # (bs, seq_len_kv, d_model)

        # rearrange per head:
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        # compute dot-product attention:
        out = sdpa(q, k, v, attn_mask=mask) # (bs n_heads seq_len dim_head)

        if self.gating:
            out = out.transpose(1,2) # (bs, seq_len, n_heads, dim_head)
            out = out * torch.sigmoid( gate_scores )            # (bs, seq_len, n_heads, dim_head)
            out = rearrange(out, "b n h d -> b n (h d)")        # (bs, seq_len, d_model)
        else:
            out = rearrange(out, "b h n d -> b n (h d)", h=h) # (bs, seq_len, d_model)

        return self.resid_drop(self.to_out(out))    # (bs, seq_len, dim_query)
