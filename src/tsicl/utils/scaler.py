import abc
from typing import Optional, Union

import torch


# std below which a context counts as constant, when `min_std` guarding is on (TimesFM-3's tolerance):
CONSTANT_STD_TOL = 1e-6


def znorm_nan(
    x: torch.Tensor,
    min_std: float | None = None,
    eps: float = 1e-7,
    ref: torch.Tensor | None = None
) -> torch.Tensor:
    """z-normalization of covariates `(bs, C, T, 1)` along time, ignoring NaN (unobserved values). `ref`
    `(bs, C, T_ref, 1)`: the mean and std are those of `ref` instead of `x` (imputation of the missing steps only
    normalizes the covariates as when the whole grid is queried)."""
    stats = x if ref is None else ref
    mean = torch.nanmean(stats, dim=-2, keepdim=True)
    var = torch.nanmean((stats - mean) ** 2, dim=-2, keepdim=True)
    std = torch.sqrt(torch.nan_to_num(var, nan=0.0)) + eps
    if min_std is not None:
        std = torch.where(std < min_std, torch.ones_like(std), std)
    return (x - torch.nan_to_num(mean, nan=0.0)) / std


class AbstractCustomScaler(abc.ABC):

    @abc.abstractmethod
    def fit(
        self,
        X: torch.Tensor
    ) -> None: ...

    @abc.abstractmethod
    def transform(
        self,
        X: torch.Tensor
    ) -> torch.Tensor: ...

    @abc.abstractmethod
    def inv_transform(
        self,
        X: torch.Tensor
    ) -> torch.Tensor: ...


class CustomStandardScaler(AbstractCustomScaler):

    def __init__(
        self,
        dim: Union[int, tuple] = 1,
        epsilon: float = 1e-5,
        min_std: float | None = None
    ) -> None:

        self.mean    = torch.empty((1,))
        self.std     = torch.empty((1,))
        self.dim     = dim
        self.epsilon = epsilon
        self.min_std = min_std
        
    def fit(
        self,
        X: torch.Tensor,
        mask: torch.Tensor | None = None
    ) -> None:
         
        # X has shape (batch_size, grid_size, d) (in general: d=1)
        
        if mask is not None:
            assert mask.shape == X.shape
            x = X.clone()
            x[mask] = torch.nan
        else:
            x = X

        self.mean: torch.Tensor = torch.nan_to_num( torch.nanmean(x, dim=self.dim, keepdim=True), nan=0.0)
        scale = torch.nan_to_num( (x - self.mean).square().nanmean(dim=self.dim, keepdim=True).sqrt(), nan=1.0)
        if self.min_std is not None:
            self.std: torch.Tensor = torch.where(scale < self.min_std, 1.0, scale)
        else:
            self.std: torch.Tensor = torch.where(scale==0, self.epsilon, scale)

        # self.std: torch.Tensor  = torch.std(X, dim=self.dim, keepdim=True) + self.epsilon

    def transform(
        self,
        X: torch.Tensor
    ) -> torch.Tensor:

        X_transform = (X - self.mean) / self.std

        return X_transform
    
    def inv_transform(
        self,
        X: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        if mask is not None:
            std  = self.std[mask]
            mean = self.mean[mask]
        else:
            std  = self.std
            mean = self.mean

        X_inv_transform = X * std + mean

        return X_inv_transform


class CustomMinmaxScaler(AbstractCustomScaler):

    def __init__(
        self,
        dim: int = 1,
        epsilon: float = 1e-8
    ) -> None:

        self.xmin    = torch.empty((1,))
        self.xmax    = torch.empty((1,))
        self.dim     = dim
        self.epsilon = epsilon
        
    def fit(
        self,
        X: torch.Tensor
    ) -> None:
         
        # X has shape (batch_size, grid_size, d) (in general: d=1)
        self.xmin: torch.Tensor = torch.min(X, dim=self.dim, keepdim=True)[0]
        self.xmax: torch.Tensor = torch.max(X, dim=self.dim, keepdim=True)[0]

    def transform(
        self,
        X: torch.Tensor
    ) -> torch.Tensor:

        X_transform = (X - self.xmin) / (self.xmax - self.xmin + self.epsilon)

        return X_transform
    
    def inv_transform(
        self,
        X: torch.Tensor
    ) -> torch.Tensor:

        X_inv_transform = (self.xmax - self.xmin + self.epsilon) * X + self.xmin

        return X_inv_transform


class LinearDetrender:
    """Least-squares linear trend fitted on the context, removed only where it dominates.

    Follows the linear detrending of TimesFM-3 (`use_linear_detrending`): a line is fitted
    on the observed context of each series, and it is removed from that series when the
    residual std falls below `threshold` x the original std, i.e. when the trend explains
    more than `1 - threshold**2` of the context variance (75% at the default 0.5). The
    model then forecasts the residual, and the extrapolated line is added back.

    The line is fitted against the time coordinates rather than the sample index, so
    irregular / sparse contexts are handled as they are. Only the slope is removed: the
    level is left to the z-normalization that follows.
    """

    def __init__(
        self,
        threshold: float = 0.5
    ) -> None:

        self.threshold = threshold
        self.slope     = torch.empty((1,))
        self.t_mean    = torch.empty((1,))
        self.applied   = torch.empty((1,))

    def fit(
        self,
        X: torch.Tensor,
        coords: torch.Tensor
    ) -> None:
        """
        X, coords : torch.Tensor
            Context values and their time coordinates, shape `(bs, T, 1)`. NaNs are ignored.
        """

        valid = torch.isfinite(X)
        n     = valid.sum(dim=1, keepdim=True).float()
        n_    = n.clamp_min(1.0)

        # centered moments (in fp32 at least, the coordinates are small numbers):
        x = torch.where(valid, X, 0.0).float()
        t = torch.where(valid, coords, 0.0).float()
        t_mean = t.sum(dim=1, keepdim=True) / n_
        x_mean = x.sum(dim=1, keepdim=True) / n_
        dt = torch.where(valid, t - t_mean, 0.0)
        dx = torch.where(valid, x - x_mean, 0.0)

        var_t = dt.square().sum(dim=1, keepdim=True) / n_
        var_x = dx.square().sum(dim=1, keepdim=True) / n_
        cov   = (dt * dx).sum(dim=1, keepdim=True) / n_

        slope = torch.where(var_t > 0, cov / var_t.clamp_min(1e-30), 0.0)

        # variance of the least-squares residuals, `var_x - slope * cov`:
        var_res = (var_x - slope * cov).clamp_min(0.0)

        # strict inequality: a constant context (var_x == 0) is never detrended
        self.applied = (var_res.sqrt() < self.threshold * var_x.sqrt()) & (n >= 2)   # (bs, 1, 1)
        self.slope   = torch.where(self.applied, slope, 0.0)
        self.t_mean  = t_mean

    def _trend(self, coords: torch.Tensor) -> torch.Tensor:
        return self.slope * (coords.float() - self.t_mean)                          # (bs, T, 1)

    def transform(
        self,
        X: torch.Tensor,
        coords: torch.Tensor
    ) -> torch.Tensor:

        return (X - self._trend(coords)).to(X.dtype)

    def inv_transform(
        self,
        X: torch.Tensor,
        coords: torch.Tensor
    ) -> torch.Tensor:
        """X can carry several values per time step (e.g. quantiles), shape `(bs, T, Q)`."""

        return (X + self._trend(coords)).to(X.dtype)

