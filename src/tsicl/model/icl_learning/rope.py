"""
Rotary positional embedding 

Copy from https://github.com/lucidrains/rotary-embedding-torch

ACKNOWLEDGEMENT:
https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_model/rope.py
"""

from __future__ import annotations

from math import pi
from typing import Literal

from einops import rearrange, repeat
import torch
from torch import Tensor, einsum, nn


def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d


def rotate_half(x):
    """rotary embedding helper functions"""
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


@torch.autocast("cuda", enabled=False)
def apply_rotary_emb(freqs, t, start_index=0, scale=1.0, seq_dim=-2):
    dtype = t.dtype
    # freqs --> (seq_len, dim_head)
    # t --> (batch_shape, nh, seq_len, dim_head)

    if t.ndim == 3:
        seq_len = t.shape[seq_dim]
        freqs = freqs[-seq_len:]
    if t.ndim == 4 and freqs.ndim == 3:
        assert t.size(0) == freqs.size(0)
        freqs = freqs.unsqueeze(1) # (bs, 1, seq_len, dim_head)

    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim

    assert (
        rot_dim <= t.shape[-1]
    ), f"feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}"

    # Split t into three parts: left, middle (to be transformed), and right
    t_left = t[..., :start_index]
    t_middle = t[..., start_index:end_index]
    t_right = t[..., end_index:]

    # Apply rotary embeddings without modifying t in place
    t_transformed = (t_middle * freqs.cos() * scale) + (rotate_half(t_middle) * freqs.sin() * scale)

    out = torch.cat((t_left, t_transformed, t_right), dim=-1)

    return out.type(dtype)


class RotaryEmbedding(nn.Module):
    """
    RotaryEmbedding is a module that implements rotary positional embeddings for
    use in transformer models. Rotary embeddings encode positional information
    in a way that allows continuous rotation of embeddings, enhancing the model's
    ability to capture long-range dependencies and positional relations.

    Attributes:
        dim (int):
            The dimension of the embeddings.

        custom_freqs (Tensor | None):
            Custom frequency tensor for the embeddings.
            If None, default frequencies based on the 'freqs_for' parameter are used.

        freqs_for (Literal['lang', 'pixel', 'constant']):
            Specifies the type of frequencies to use:
            'lang' for language, 'pixel' for image data, or 'constant' for a fixed frequency.

        theta (float):
            A base scaling factor for the rotary embeddings.

        max_freq (int):
            The maximum frequency for pixel-based embeddings.

        num_freqs (int):
            The number of frequencies to use when 'freqs_for' is 'constant'.

        learned_freq (bool):
            If True, the frequencies are learnable parameters.

        use_xpos (bool):
            If True, uses extrapolatable rotary embeddings (XPOS).

        xpos_scale_base (float):
            The base scaling factor used for XPOS.

        interpolate_factor (float):
            Factor by which the sequence length is interpolated.

        theta_rescale_factor (float):
            Rescaling factor applied to theta for longer sequence lengths.

        seq_before_head_dim (bool):
            If True, sequences are handled before the head dimension.

        cache_if_possible (bool):
            If True, caches computed frequencies and scales to optimize performance.

    Methods:
        tmp_store(key, value):
            Temporarily stores a value in a non-persistent buffer.

        get_seq_pos(seq_len, device, dtype, offset=0):
            Computes the sequence positions used in the rotary embedding process.

        rotate_queries_or_keys(t, seq_dim=None, offset=0, scale=None):
            Applies rotary embedding to queries or keys.

        get_scale(t, seq_len=None, offset=0):
            Computes scaling factors for XPOS.

        forward(t, seq_len=None, offset=0):
            Computes and applies the rotary embeddings based on the input tensor `t`.
    """

    def __init__(
        self,
        dim,
        custom_freqs: Tensor | None = None,
        freqs_for: Literal["lang", "pixel", "constant"] = "lang",
        theta=10000,
        max_freq=10,
        num_freqs=1,
        learned_freq=False,
        use_xpos=False,
        xpos_scale_base=512,
        interpolate_factor=1.0,
        theta_rescale_factor=1.0,
        seq_before_head_dim=False,
        cache_if_possible=True,
    ):
        super().__init__()
        # proposed by reddit user bloc97, to rescale rotary embeddings to longer sequence length without fine-tuning
        # has some connection to NTK literature
        # https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/

        theta *= theta_rescale_factor ** (dim / (dim - 2))

        self.freqs_for = freqs_for

        if exists(custom_freqs):
            freqs = custom_freqs
        elif freqs_for == "lang":
            freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        elif freqs_for == "pixel":
            freqs = torch.linspace(1.0, max_freq / 2, dim // 2) * pi
        elif freqs_for == "constant":
            freqs = torch.ones(num_freqs).float()

        self.cache_if_possible = cache_if_possible

        self.tmp_store("cached_freqs", None)
        self.tmp_store("cached_scales", None)

        assert isinstance(freqs, torch.Tensor)
        self.freqs = nn.Parameter(freqs, requires_grad=learned_freq)

        self.learned_freq = learned_freq

        # default sequence dimension

        self.seq_before_head_dim = seq_before_head_dim
        self.default_seq_dim = -3 if seq_before_head_dim else -2

        # default max_rope_seq_len
        default_rope_seq_len = 4_096 * 4
        self.compute_freqs(torch.arange(default_rope_seq_len), should_cache=True) # (max_rope_len, d)

        # interpolation factors

        assert interpolate_factor >= 1.0
        self.interpolate_factor = interpolate_factor

        # xpos

        self.use_xpos = use_xpos
        if not use_xpos:
            self.tmp_store("scale", None)
            return

        scale = (torch.arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)
        self.scale_base = xpos_scale_base
        self.tmp_store("scale", scale)

        # add apply_rotary_emb as static method

        self.apply_rotary_emb = staticmethod(apply_rotary_emb)

    def tmp_store(self, key, value):
        self.register_buffer(key, value, persistent=False)

    def get_seq_pos(self, seq_len, device, dtype, offset=0):
        return (torch.arange(seq_len, device=device, dtype=dtype) + offset) / self.interpolate_factor

    def compute_freqs(self, t:torch.Tensor, should_cache: bool = False) -> torch.Tensor:

        freqs = self.freqs
        
        freqs = einsum("..., f -> ... f", t.type(freqs.dtype), freqs)
        freqs = repeat(freqs, "... n -> ... (n r)", r=2) # (seq_len, dim_head) or (bs, seq_len, dim_head)

        if should_cache:
            self.tmp_store("cached_freqs", freqs.detach())

        return freqs
    
    def rotate_queries_or_keys(
        self,
        t: torch.Tensor,
        pos: torch.Tensor | None = None,
        seq_dim: int | None = None,
        offset: int = 0,
        scale: torch.Tensor | None = None
    ):
        # q --> (batch_shape, nh, q_len, hs) q_len = target_len
        # k --> (batch_shape, nh, k_len, hs) k_len = src_len
        # pos --> (bs, seq_len)

        seq_dim = default(seq_dim, self.default_seq_dim)
        assert isinstance(seq_dim, int)

        assert not self.use_xpos or exists(
            scale
        ), "you must use `.rotate_queries_and_keys` method instead and pass in both queries and keys, for length extrapolatable rotary embeddings"

        device, dtype, seq_len = t.device, t.dtype, t.shape[seq_dim]

        if pos is None:
            seq = self.get_seq_pos(seq_len, device=device, dtype=dtype, offset=offset) # (seq_len,)
        else:
            seq = (pos + offset) / self.interpolate_factor
            seq_len = None

        freqs = self.forward(seq, seq_len=seq_len, offset=offset) # (bs, seq_len, dim_head) / (seq_len, dim_head)

        if seq_dim == -3:
            freqs = rearrange(freqs, "n d -> n 1 d")

        return apply_rotary_emb(freqs, t, scale=default(scale, 1.0), seq_dim=seq_dim) # type: ignore

    def get_scale(self, t: Tensor, seq_len: int | None = None, offset=0):
        assert self.use_xpos

        should_cache = self.cache_if_possible and exists(seq_len)

        if should_cache and exists(self.cached_scales) and (seq_len + offset) <= self.cached_scales.shape[0]: # type: ignore
            return self.cached_scales[offset : (offset + seq_len)]

        scale = 1.0
        if self.use_xpos:
            power = (t - len(t) // 2) / self.scale_base
            scale = self.scale ** rearrange(power, "n -> n 1")
            scale = torch.cat((scale, scale), dim=-1)

        if should_cache:
            self.tmp_store("cached_scales", scale)

        return scale

    @torch.autocast("cuda", enabled=False)
    def forward(self, t: Tensor, seq_len=None, offset=0):
        should_cache = (
            self.cache_if_possible and not self.learned_freq and exists(seq_len) and self.freqs_for != "pixel"
        )

        # cache for regular rope:
        if should_cache and exists(self.cached_freqs) and (offset + seq_len) <= self.cached_freqs.shape[0]:
            return self.cached_freqs[offset : (offset + seq_len)].detach()

        # cache for t (positions) in random order:
        elif should_cache and exists(self.cached_freqs) and seq_len is None:
            freqs = self.cached_freqs # (max_rope_len, dim_head) t (bs, seq_len)
            return freqs[t] # (bs, seq_len, dim_head)

        return self.compute_freqs(t, should_cache=should_cache)
        # freqs = self.freqs
        # freqs = einsum("..., f -> ... f", t.type(freqs.dtype), freqs)
        # freqs = repeat(freqs, "... n -> ... (n r)", r=2) # (seq_len, dim_head) or (bs, seq_len, dim_head)
        # if should_cache:
        #     self.tmp_store("cached_freqs", freqs.detach())
        # return freqs