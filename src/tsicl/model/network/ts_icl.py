from typing import Tuple

import torch
import torch.nn as nn
from einops import rearrange

from ..encoder import PerceiverEncoder
from ..icl_learning import ICLearningCrossAttn


class TSICLNetwork(nn.Module):
    """ TS-ICL Network: Perceiver-based encoder + Transformer ICL decoder."""

    def __init__(
        self,
        encoder: PerceiverEncoder,
        head: ICLearningCrossAttn,
        apply_asinh_transform: bool = False,
        detrend_threshold: bool | None = None,
        constant_std_to_one: bool = False,
        *args,
        **kwargs
    ):        
        super().__init__()

        self.encoder = encoder
        assert isinstance(self.encoder, PerceiverEncoder)

        self.tf_icl = head
        assert isinstance(self.tf_icl, ICLearningCrossAttn)

        self.to_tf_icl = nn.Linear(self.encoder.out_dim, self.tf_icl.d_model)
        self.apply_asinh_transform = apply_asinh_transform
        self.constant_std_to_one   = constant_std_to_one
        self.detrend_threshold     = detrend_threshold
        
    def _prepare_inputs(
        self,
        series: torch.Tensor,
        series_covar: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:

        # values follow the dtype of the weights; coordinates do NOT,
        # they stay in fp32 all the way to the frequency embeddings:
        dtype = self.to_tf_icl.weight.dtype
        series = series.to(dtype)
        if series_covar is not None:
            series_covar = series_covar.to(dtype)

        if self.apply_asinh_transform:
            series = torch.asinh(series)
            if series_covar is not None:
                series_covar = torch.asinh(series_covar)
        
        return series, series_covar
    
    def _prepare_outputs(
        self,
        series: torch.Tensor
    ) -> torch.Tensor:
        
        if self.apply_asinh_transform:
            series = torch.sinh(series)
        
        return series
    
    def set_chunk_tokens(self, tokens: int | None) -> None:
        """Inference in chunks of about `tokens` tokens (None: all at once), in the encoder (rows encoded apart, without
        channel mixing) and in the row layers of the ICL head (`cov_mode="rows"`). Each chunked step is independent
        along the chunked axis: same values as all at once, in bounded memory, for series with many variables."""
        for module in (self.encoder, self.tf_icl):
            if hasattr(type(module), "chunk_tokens"):
                module.chunk_tokens = None if tokens is None else max(1, int(tokens))

    def forward(
        self,
        series: torch.Tensor,
        coords: torch.Tensor,
        target_coords: torch.Tensor,
        series_covar: torch.Tensor | None = None,
        coords_covar: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        return_stats: bool = False,
        sample_posterior: bool = False,
        undo_asinh_transform: bool = True,
        return_latent_only: bool = False,
        grid_len: int | None = None,
        series_covar_head: torch.Tensor | None = None
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:


        # prepare inputs (asinh transform, etc.):
        series, series_covar = self._prepare_inputs(series, series_covar)
        # `series_covar_head` (B, C, T_ctx + T_query, 1): the covariates the ICL head reads, aligned with
        # `target_coords`, when the encoder reads them on other steps (`series_covar` at `coords_covar`: imputation of
        # the missing steps only, the encoder seeing the covariates on the whole grid as when every step is queried)
        if series_covar_head is not None:
            _, series_covar_head = self._prepare_inputs(series, series_covar_head)

        # encode:
        out = self.encoder(
            series             = series,
            coords             = coords,
            series_covar       = series_covar if series_covar is not None else None,
            coords_covar       = coords_covar if coords_covar is not None else None,
            mask               = mask,
            target_coords      = target_coords,
            return_stats       = return_stats,
            sample_posterior   = sample_posterior,
            return_latent_only = return_latent_only
        )
        
        if return_latent_only:
            latents = out
            assert isinstance(latents, torch.Tensor)
            return latents # (bs, num_tokens, hidden_dim)
        
        elif return_stats:
            localized_latents, kl_loss, mean, logvar = out
        
        else:
            localized_latents, kl_loss = out
        # localized_latents -> (bs, seq_len, num_bandwidth, pos_embed_dim)

        # stack freq scales:
        localized_latents = rearrange(localized_latents, '... s d -> ... (s d)')

        # map to ICL d_model:
        localized_latents = self.to_tf_icl(localized_latents) # (bs, seq_len, d_model) or (bs, C, seq_len, d_model)

        # encoder without channel mixing: features of every channel, (bs, C, seq_len, d_model);
        # a single channel (no covariates) goes back to (bs, seq_len, d_model)
        if localized_latents.ndim == 4 and localized_latents.shape[1] == 1:
            localized_latents = localized_latents[:, 0]
        
        pos = None
        if self.tf_icl.use_rope:
            assert isinstance(grid_len, int), "ROPE positional encoding requires providing the total grid_len as an int"
            pos = (target_coords * torch.tensor(grid_len)).to(series.device)

        # ICL Transformer head:
        out = self.tf_icl(
            R       = localized_latents, # (bs, seq_len, d_model)
            y_train = series,            # (bs, context_len, 1)
            y_cov   = series_covar if series_covar_head is None else series_covar_head,
            pos     = pos                # (bs, seq_len, 1)
        )                                # --> (bs, seq_len - context_len, 1)

        if undo_asinh_transform:
            out = self._prepare_outputs(out) # (bs, seq_len - context_len, 1)

        if return_stats:
            return out, kl_loss, mean, logvar

        return out, kl_loss