from __future__ import annotations

from typing import Callable, Tuple

import torch
from einops import rearrange, repeat
from torch import Tensor, nn
import torch.nn.functional as F

from ..encoder.blocks.attention import CrossAttention, FeedForward, sdpa
from ..encoder.blocks.utils import PreNorm, PreNormCross, GEGLU
from .encoders import Encoder
from .fast_inference import fast_rows_forward, fast_rows_ok

# ACKNOWLEDGEMENT: code adapted from TabICL implementation:
# https://github.com/soda-inria/tabicl/tree/main


class VariableAttention(nn.Module):
    """Self-attention across the variables of every time step, for inputs of shape
    (N, K, D) with N = batch x timesteps. N easily exceeds the CUDA grid cap of the attention
    kernels (~65k) on long contexts, which `nn.MultiheadAttention` does not handle (illegal memory
    access): the attention goes through `sdpa`, which splits the batch when needed."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        bias: bool = True
    ):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        nn.init.normal_(self.out_proj.weight, std=0.02)   # starts close to the univariate model
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: Tensor
    ) -> Tensor:
        N, K, D = x.shape
        q, k, v = self.in_proj(x).view(N, K, 3, self.nhead, D // self.nhead).permute(2, 0, 3, 1, 4)  # (N, h, K, hd) each
        out = sdpa(q.contiguous(), k.contiguous(), v.contiguous())                                   # (N, h, K, hd)
        return self.out_proj(out.transpose(1, 2).reshape(N, K, D))


class ICLearningCrossAttn(nn.Module):

    # inference only: the row layers (`cov_mode="rows"`) process about this many tokens at once (None: all at once).
    # Each step of a layer is independent along one axis (the variables at every time step, then every row in time),
    # so chunking it gives the same values in bounded memory. Set by `TSICLNetwork.set_chunk_tokens`; not saved.
    chunk_tokens: int | None = None
    """Dataset-wise in-context learning with automatic hierarchical classification support.

    This module implements in-context learning that:
    1. Takes row representations and training labels as input
    2. Conditions the model on training examples
    3. Makes predictions for test examples based on learned patterns
    4. Automatically handles both small and large label spaces

    Parameters
    ----------
    d_model : int
        Model dimension

    num_blocks : int
        Number of blocks used in the ICL encoder (MHA + RoPE)

    nhead : int
        Number of attention heads of the ICL encoder

    dim_feedforward : int
        Dimension of the feedforward network of the ICL encoder

    cross_heads : int
        Number of cross-attn heads used to embed the values and covar

    cross_dim_head : int
        Dim of each cross-attn head used to embed the values and covar

    dropout : float, default=0.0
        Dropout probability

    activation : str or unary callable, default="gelu"
        The activation function used in the feedforward network, can be
        either string ("relu" or "gelu") or unary callable

    norm_first : bool, default=True
        If True, uses pre-norm architecture (LayerNorm before attention and feedforward)
    """

    def __init__(
        self,
        d_model: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        cross_heads: int = 4,
        cross_dim_head: int = 64,
        dropout: float = 0.0,
        activation: str | Callable[[Tensor], Tensor] = "gelu",
        norm_first: bool = True,
        use_rope: bool = False,
        rope_base: int = 10_000,
        use_geglu: bool = False,
        start_quantile: float = 0.05,
        end_quantile: float = 0.95,
        nb_quantiles: int = 19,
        quantile_median: int = 9,
        sep_tokens: int = 2,
        decoder_mult: int = 2,
        attn_bias: bool = True,
        cov_mode: str = "fusion",
        var_nhead: int = 4,
        value_mode: str = "split",
    ):
        super().__init__()
        self.norm_first = norm_first
        self.use_rope   = use_rope

        assert cov_mode in ("fusion", "rows"), f"cov_mode must be `fusion` or `rows`, got {cov_mode!r}"
        self.cov_mode = cov_mode

        assert value_mode in ("split", "unified"), f"value_mode must be `split` or `unified`, got {value_mode!r}"
        assert value_mode == "split" or cov_mode == "rows", "value_mode=unified needs cov_mode=rows"
        self.value_mode = value_mode

        self.tf_icl = Encoder(
            num_blocks      = num_blocks,
            d_model         = d_model,
            nhead           = nhead,
            dim_feedforward = dim_feedforward,
            dropout         = dropout,
            activation      = activation,
            norm_first      = norm_first,
            use_rope        = use_rope,
            rope_base       = rope_base,
            bias            = attn_bias
        )
        if self.norm_first:
            self.ln = nn.LayerNorm(d_model)

        # value projector:
        self.y_encoder   = nn.Linear(1, d_model)

        # covar projector:
        if cov_mode == "fusion":
            self.cov_encoder = nn.Linear(1, d_model)
        else:
            # value of a covariate row: MLP(x_c,t) added to the row's encoder features; a learned
            # token where the covariate is not observed (past-only covariates on the horizon)
            if value_mode == "split":
                self.cov_tok = nn.Sequential(nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            else:
                # role of a row: 0 = target (decoded), 1 = covariate; zero init, so that a
                # target row starts exactly as the target row of "split" (warm start)
                self.role_emb = nn.Parameter(torch.zeros(2, d_model))
            self.cov_missing = nn.Parameter(torch.randn(d_model) * .05)
            self.var_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_blocks)])
            self.var_attn = nn.ModuleList([VariableAttention(d_model, var_nhead, bias=attn_bias) for _ in range(num_blocks)])

        # learnable tokens:
        self.target_token = nn.Parameter(torch.randn(1, d_model) * .05)
        self.sep_token    = nn.Parameter(torch.randn(sep_tokens, d_model) * .05)

        # cross-attn layer:
        self.cross_attn   = nn.ModuleList(
            [
                PreNormCross(
                    d_model,
                    CrossAttention(
                        query_dim = d_model,
                        key_dim   = d_model,
                        value_dim = d_model,
                        heads     = cross_heads,
                        dim_head  = cross_dim_head,
                        headwise_attn_output_gate = False
                    ),
                    k_dim    = d_model,
                    v_dim    = d_model
                ),
                PreNorm(d_model, FeedForward(d_model)),
            ]
        )

        if not attn_bias:
            for m in self.cross_attn.modules():
                if isinstance(m, CrossAttention) and m.to_out.bias is not None:
                    m.to_out.register_parameter("bias", None)

        # quantile head:
        if use_geglu:
            self.decoder = nn.Sequential(
                nn.Linear(d_model, d_model * decoder_mult * 2),
                GEGLU(),
                nn.Linear(d_model * decoder_mult, nb_quantiles)
            )
        else:
            self.decoder = nn.Sequential(
                nn.Linear(d_model, d_model * decoder_mult),
                nn.GELU(),
                nn.Linear(d_model * decoder_mult, nb_quantiles)
            )

        self.start_quantile  = start_quantile
        self.end_quantile    = end_quantile
        self.nb_quantiles    = nb_quantiles
        self.quantile_median = quantile_median
        self.d_model         = d_model

        self.register_buffer(
            "quantile_levels",
            torch.linspace(start_quantile, end_quantile, nb_quantiles),
            persistent = False
        )

    def _build_query(
        self,
        bs: int,
        seq_len: int,
    ) -> torch.Tensor:
        return repeat(self.target_token, "1 d -> (b T) 1 d", b=bs, T = seq_len) # (bs x T, 1, d)

    def _build_kv(
        self,
        bs: int,
        seq_len: int,
        z: torch.Tensor | None = None,
        z_cov: torch.Tensor | None = None,
        z_cov_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:

        seq = []
        attn_mask = None

        kv_seq_len = 0

        # 1. if y is available, this is the first token:
        if z is not None:
            assert z.size(1) == seq_len
            seq.append(
                rearrange(z, 'b T d -> (b T) 1 d') # (bs x T_, 1, d)
            )
            kv_seq_len += 1

        # 2. add sep tokens:
        seq.append(
            repeat(self.sep_token, "m d -> (b T) m d", b=bs, T = seq_len)   # (bs x T_, 2, d)
        )
        kv_seq_len += len(self.sep_token)

        # 3. if available, add covariate tokens:
        if z_cov is not None:
            assert z_cov_mask is not None
            assert z_cov.size(2) == z_cov_mask.size(2) == seq_len
            assert not z_cov.isnan().any()
            # z_cov (bs c t d)
            # z_cov_mask (bs c t 1)

            seq.append(
                rearrange(z_cov, "b c t d -> (b t) c d", b=bs, t=seq_len)
            )

            # build attention mask:
            if (~z_cov_mask).any():
                attn_mask = torch.cat([
                    torch.ones( bs * seq_len, 1, 1, kv_seq_len).bool().to(z_cov.device), # (bs x T_, 1, 1, 1+2)
                    rearrange( z_cov_mask, 'b c T 1 -> (b T) 1 1 c' )     # (bs x T_, 1, 1, C)
                ], dim = 3)
                # (bs x T_, 1, 1, kv_seq_len)

            kv_seq_len += z_cov.size(1)

        kv = torch.cat( seq, dim=1 ) # (vs x T_, kv_seq_len, d)    
        assert kv.size(1) == kv_seq_len
        if attn_mask is not None:
            assert attn_mask.size(3) == kv_seq_len

        return kv, attn_mask

    def _build_icl_features(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        # q (bs x T_, 1, d)
        # kv (bs x T_, C', d)
        # attn_mask (bs x T_, 1, 1, C')

        # check dim:
        assert q.size(1) == 1
        if attn_mask is not None:
            assert attn_mask.ndim == 4
            assert attn_mask.size(1) == attn_mask.size(2) == 1
            assert attn_mask.size(-1) == kv.size(1)

        # get cross-attn layers:
        cross_attn, cross_ff = self.cross_attn

        # cross-attn on learnable query:
        x = cross_attn(
            q, # query_tr: x [(b T_ctx) 1 d]
            k = kv,   # kv_tr: [(b T_ctx) 1+2+C d]
            v = kv,   # kv_tr: [(b T_ctx) 1+2+C d]
            mask = attn_mask # (bs x T_ctx, 1, 1, 1+2+C)
        ) + q # (bs x T_ctx, 1, d)
        x = cross_ff(x) + x

        return x

    def _value_fusion(self, R: Tensor, y_train: Tensor) -> Tensor:
        """The target row's tokens: R plus the cross-attention fusion of its value (context)
        or of the separator tokens (horizon), i.e. `_icl_predictions` without covariates."""
        train_size, bs = y_train.shape[1], len(y_train)
        x = repeat(self.target_token, "1 d -> (b T) 1 d", b=bs, T=R.shape[1])
        y = self.y_encoder(y_train.to(self.y_encoder.weight.dtype))

        train_seq = torch.cat([rearrange(y, 'b T d -> (b T) 1 d'),
                               repeat(self.sep_token, "m d -> (b T) m d", b=bs, T=train_size)], dim=1)
        test_seq = repeat(self.sep_token, "m d -> (b T) m d", b=bs, T=R.shape[1] - train_size)
        cross_attn, cross_ff = self.cross_attn

        x_tr = cross_attn(x[:len(train_seq)], k=train_seq, v=train_seq) + x[:len(train_seq)]
        x_tr = rearrange(cross_ff(x_tr) + x_tr, '(b T) 1 d -> b T d', b=bs)
        R = R.clone()
        R[:, :train_size] = R[:, :train_size] + x_tr
        if len(test_seq) > 0:
            x_te = cross_attn(x[:len(test_seq)], k=test_seq, v=test_seq) + x[:len(test_seq)]
            x_te = rearrange(cross_ff(x_te) + x_te, '(b T) 1 d -> b T d', b=bs)
            R[:, train_size:] = R[:, train_size:] + x_te
        return R
    
    def _fuse_values(self, y: Tensor) -> Tensor:
        """Value embedding of `value_mode="unified"`: the value fusion of the target row
        (`_value_fusion` on the context) applied to any set of values, y: (M, 1) -> (M, D)."""
        x = repeat(self.target_token, "1 d -> m 1 d", m=len(y))
        e = self.y_encoder(y.to(self.y_encoder.weight.dtype))

        kv = torch.cat([e[:, None], repeat(self.sep_token, "k d -> m k d", m=len(y))], dim=1)
        cross_attn, cross_ff = self.cross_attn
        x = cross_attn(x, k=kv, v=kv) + x
        return (cross_ff(x) + x)[:, 0]

    def _unknown_target(self) -> Tensor:
        """Token of a target value to predict: the value fusion of the horizon (separator
        tokens only), as in `_value_fusion`, (D,)."""
        x, kv = self.target_token[None], self.sep_token[None]
        cross_attn, cross_ff = self.cross_attn
        x = cross_attn(x, k=kv, v=kv) + x
        return (cross_ff(x) + x)[0, 0]
    
    def _unified_rows(self, R: Tensor, y_train: Tensor, y_cov: Tensor | None) -> Tensor:
        """Input tokens of `value_mode="unified"`, (B, K, T, D).

        Row 0 is the target, rows 1.. the series of `y_cov` (B, C, T_cov, 1); a row of y_cov is a
        target too where `target_rows` (B, C) is True: its values after the context are then
        never read (forced unknown), they are what the model predicts -- unless `target_values_given`
        (joint multivariate imputation): their observed values after the context are then read, their NaN
        are the unknown points to predict.
        """
        bs, K, T, D = R.shape
        train_size = y_train.shape[1]
        nan = lambda n: torch.full((bs, n, T - train_size, 1), float("nan"), dtype=R.dtype, device=R.device)
        V = [torch.cat([y_train.to(R.dtype)[:, None], nan(1)], dim=2)]       # (B, 1, T, 1)
        is_target = torch.zeros(bs, K, dtype=torch.bool, device=R.device)
        is_target[:, 0] = True
        if K > 1:
            assert y_cov is not None
            v = y_cov.to(R.dtype)
            if v.shape[2] < T:     # past-only: not observed on the horizon
                v = torch.cat([v, nan(v.shape[1])], dim=2)

            V.append(v)
        V = torch.cat(V, dim=1)[..., 0]                                       # (B, K, T)
        observed = torch.isfinite(V)
        tok = R.new_zeros(bs, K, T, D)
        values = V[observed][:, None]
        step = len(values) if self.chunk_tokens is None else max(1, self.chunk_tokens)
        tok[observed] = torch.cat([self._fuse_values(v) for v in values.split(step)]).to(R.dtype) if len(values) \
            else values.new_zeros(0, D).to(R.dtype)
        unknown = torch.where(is_target[:, :, None, None], self._unknown_target().to(R.dtype), self.cov_missing.to(R.dtype))
        tok = torch.where(observed[..., None], tok, unknown)
        role = self.role_emb.to(R.dtype)[(~is_target).long()]                 # (B, K, D)

        return R + tok + role[:, :, None]
    
    def _rows_layer(
        self,
        X: Tensor,
        block: nn.Module,
        ln: nn.Module,
        va: nn.Module,
        train_size: int,
        pos_k: Tensor | None
    ) -> Tensor:
        """One layer of `_icl_predictions_rows`: attention across the variables at every time
        step, then the ICL block in time on every row. X: (B, K, T, D) -> (B, K, T, D)."""
        bs, K, T, D = X.shape
        if K > 1:   # attention across the variables, at every time step
            Z = X.permute(0, 2, 1, 3).reshape(bs * T, K, D)
            step = self._chunk(K, len(Z))
            if step >= len(Z):
                Z = Z + va(ln(Z))
            else:   # updated in place, by chunks of time steps, on a copy of X (a view when T == 1)
                if Z.untyped_storage().data_ptr() == X.untyped_storage().data_ptr():
                    Z = Z.clone()
                for a in range(0, len(Z), step):
                    Z[a:a + step] += va(ln(Z[a:a + step]))
            X = Z.view(bs, T, K, D).permute(0, 2, 1, 3)
            del Z
        X = X.reshape(bs * K, T, D)
        step = self._chunk(T, len(X))
        if step >= len(X):
            return block(q=X, attn_mask=train_size, rope=self.tf_icl.rope, pos=pos_k).view(bs, K, T, D)
        # every row in time, by chunks of rows, written into one output
        out = torch.empty_like(X)
        for a in range(0, len(X), step):
            out[a:a + step] = block(q=X[a:a + step], attn_mask=train_size, rope=self.tf_icl.rope,
                                    pos=pos_k[a:a + step] if pos_k is not None else None)
        return out.view(bs, K, T, D)

    def _chunk(self, unit_tokens: int, n: int) -> int:
        """Units of `unit_tokens` tokens per chunk of a row layer: `n` (all) without `chunk_tokens`."""
        if self.chunk_tokens is None:
            return n
        return max(1, self.chunk_tokens // max(1, unit_tokens))

    def _icl_predictions_rows(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor,
        pos: Tensor | None = None,
    ) -> Tensor:
        """one token row per variable, attention across the rows at every time step, then
        the (shared) ICL block in time on every row; the target row (0) is decoded.

        R : (B, 1 + C, T, D) encoder features of the target and of every covariate
        y_cov : (B, C, T_cov, 1) covariate values, T_cov = T (known on the horizon) or the
            context length (past-only); NaN = not observed (a learned token is used instead)
        """

        bs, K, T, D = R.shape
        train_size = y_train.shape[1]

        if self.value_mode == "unified":
            X = self._unified_rows(R, y_train, y_cov)   # (B, K, T, D)
        else:
            rows = [self._value_fusion(R[:, 0], y_train)[:, None]]
            if K > 1:
                v = y_cov.to(R.dtype)
                if v.shape[2] < T:     # past-only: not observed on the horizon
                    v = torch.cat([v, torch.full((bs, v.shape[1], T - v.shape[2], 1), float("nan"), dtype=v.dtype, device=v.device)], dim=2)
                observed = torch.isfinite(v)
                tok = torch.where(observed, self.cov_tok(torch.nan_to_num(v, nan=0.0)), self.cov_missing.to(R.dtype))
                rows.append(R[:, 1:] + tok)
            X = torch.cat(rows, dim=1)                                        # (B, K, T, D)

        # inference: the same arithmetic without the redundant / unused work, in torch or in MLX
        if fast_rows_ok(self, None, False, pos):
            mlx_head = getattr(self, "_mlx_head", None)
            # off for the calls the pipeline runs in torch (`TSICL._set_mlx`), and for inputs not on the CPU
            if mlx_head is not None and getattr(self, "mlx_enabled", True) and X.device.type == "cpu":
                return mlx_head(self, X, pos, train_size)
            return fast_rows_forward(self, X, pos, train_size)

        pos_k = pos.repeat_interleave(K, 0) if pos is not None else None
        pos_k = pos_k if self.tf_icl.use_rope else None

        for block, ln, va in zip(self.tf_icl.blocks, self.var_norm, self.var_attn):
            X = self._rows_layer(X, block, ln, va, train_size, pos_k)

        # the target row, or every row when some covariates are targets too (multivariate)
        out = X[:, 0]

        if self.norm_first:
            out = self.ln(out)

        return self.decoder(out)

    def _icl_predictions(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor | None = None,
        pos: Tensor | None = None,
    ) -> Tensor:

        bs, train_size, _ = y_train.size()
        test_size = R.size(1) - train_size
        
        # 1a. project targets: to latent space:
        # z = self.y_encoder(y_train.float())     # (bs, T_ctx, d)
        z = self.y_encoder(y_train.to(self.y_encoder.weight.dtype))     # (bs, T_ctx, d)

        # 1b. project covariates to latent space:
        z_cov_tr, z_cov_te = None, None
        cov_mask_tr, cov_mask_te = None, None
        if y_cov is not None:
            assert y_cov.shape[-2] >= train_size

            # get mask of observed covariates:
            is_observed_mask = ~torch.isnan(y_cov) # (bs, c, T, 1)

            # replace nan (missing covars) by zeroes:
            # (the replacing value does not matter, will be zeroed-out by attn mask)
            y_cov = torch.nan_to_num(y_cov, nan=0.0)

            # project covariates to latent space:
            # z_cov = self.cov_encoder(y_cov)     # (bs, C, T, d)
            z_cov = self.cov_encoder(y_cov.to(self.cov_encoder.weight.dtype))     # (bs, C, T, d)

            z_cov_tr = z_cov[...,:train_size,:]
            cov_mask_tr = is_observed_mask[...,:train_size,:]

            if z_cov.size(2) > train_size:
                assert z_cov.size(2) == R.size(1)
                z_cov_te = z_cov[...,train_size:,:]
                cov_mask_te = is_observed_mask[...,train_size:,:]
        
        # 2. build ICL train, test queries:
        q_tr = self._build_query(bs, train_size)
        q_te = self._build_query(bs, test_size)

        # 3. build ICL train, test KV:
        kv_tr, attn_mask_tr = self._build_kv(bs, train_size, z=z, z_cov=z_cov_tr, z_cov_mask=cov_mask_tr)
        kv_te, attn_mask_te = self._build_kv(bs, test_size, z_cov=z_cov_te, z_cov_mask=cov_mask_te)

        # 4. build ICL value-based features on train/test splits:
        x_tr = self._build_icl_features(q_tr, kv_tr, attn_mask_tr) # (bs x T_ctx, 1, d)
        x_te = self._build_icl_features(q_te, kv_te, attn_mask_te) # (bs x T_mis, 1, d)

        x_tr = rearrange(x_tr, '(b T) 1 d -> b T d', b=bs)  # (bs, T_ctx, d)
        x_te = rearrange(x_te, '(b T) 1 d -> b T d', b=bs)  # (bs, T_mis, d)

        # 5. update feature tensor:
        R[:, :train_size] = R[:, :train_size] + x_tr
        R[:, train_size:] = R[:, train_size:] + x_te

        # 6. to tf icl:
        src = self.tf_icl(R, attn_mask=train_size, pos=pos)
        if self.norm_first:
            src = self.ln(src)
        
        # 7. quantile head:
        out = self.decoder(src)  # (bs, T_ctx+T_mis, 1)

        return out

    def forward(
        self,
        R: Tensor,
        y_train: Tensor,
        y_cov: Tensor | None = None,
        pos: Tensor | None = None
    ) -> Tensor:
        """In-context learning based on learned row representations.

        Parameters
        ----------
        R : Tensor
            Row representations of shape (B, T, D) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - D is the dimension of row representations

        y_train : Tensor of shape (B, train_size)
            Training targets, where train_size is the position to split
            the input into training and test data

        Returns
        -------
        Tensor
            Predictions of shape (B, T-train_size, 1), which will be further handled by the training code.
        """

        train_size = y_train.shape[1]

        # v2:
        if self.cov_mode == "rows":
            # R: (B, T, D) without covariates, (B, 1 + C, T, D) with covariates
            if R.ndim == 3:
                R, y_cov = R[:, None], None
            if y_cov is not None:
                assert (y_cov.shape[2] == train_size) or (y_cov.shape[2] == R.shape[2])

            out = self._icl_predictions_rows(R, y_train, y_cov, pos=pos if self.use_rope else None) # type: ignore

        # v1:
        else:
            if y_cov is not None:
                assert (y_cov.shape[2] == train_size) or (y_cov.shape[2] == R.shape[1])
            out = self._icl_predictions(R, y_train, y_cov, pos=pos if self.use_rope else None)

        out = out[:, train_size:]

        return out

