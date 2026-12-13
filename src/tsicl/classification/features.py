"""Frozen TS-ICL imputer (or forecaster) -> pooled feature blocks.

Each channel of each series goes through ``TSICL.impute`` (inside ``TSICL._feature_mode``: no detrending, one query
token for a univariate imputation). With ``source="forecaster"`` it goes through ``TSICL.forecast`` instead (same
network layout, the forecaster's weights; past-only covariates, one step ahead, no TTA), and the same hooks pool the
forecaster's context tokens (they never attend to the query tokens: the horizon does not change them).

Forward hooks on the 12 in-context-learning blocks and on the input of the output head ("final") pool the context
tokens on the device as they are computed (the tokens are never stored):

- ``G``: context mean at 4 depths (blocks 3, 6, 9, final), ``4 x D``
- ``P``: 8 context segment means at the same 4 depths (where things happen), ``4 x 8 x D``
- ``A``: share of positive values (PPV) and max of the context tokens at 13 depths, ``13 x 2 x D``
- ``LAST``: context mean of the last depth alone (the usual frozen-embedding baseline), ``D``

(D = hidden size, 512 for the released checkpoints.) The hooks are attached for one extraction and removed after it,
so the same ``TSICL`` instance imputes and forecasts as before.

Feature cache: the features of a series only depend on what the model reads (the target channel and its covariates,
after cleaning and pooling), so a ``FeatureCache`` keyed by a hash of these inputs lets later extractions reuse them
(``TSICL.classify``: the resamples and variants of a dataset are extracted once).

Multivariate series, two modes:
    cov   (default) each channel is the target and the other channels are given as covariates (at most ``max_cov``, the
          most correlated with it on the training series): the target's tokens see the other channels.
    ind   each channel is encoded alone.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..utils.inference import resolve_device
from .data import clean, covariate_channels, pool_time, to_collection

if TYPE_CHECKING:
    from ..pipeline import TSICL

L4 = ("b3", "b6", "b9", "final")                                   # depths of G and P
ALL = tuple(f"b{i}" for i in range(1, 13)) + ("final",)            # the 12 blocks + the input of the output head
BLOCKS = ("G", "P", "A", "LAST")
N_SEGMENTS = 8


@dataclass
class FeatureBlocks:
    """Feature blocks of a collection: blocks[name] is a (n, C, d) float32 array (C = 1 for univariate series)."""
    blocks: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(next(iter(self.blocks.values())))

    def __getitem__(self, idx) -> FeatureBlocks:
        return FeatureBlocks({k: v[idx] for k, v in self.blocks.items()})


class FeatureCache:
    """Features of single series (one channel and its covariates), keyed by a hash of the model's inputs, bounded in
    host memory: the oldest entries are dropped beyond `max_gb`."""

    def __init__(self, max_gb: float = 4.0):
        self.max_bytes = int(max_gb * 2 ** 30)
        self.nbytes = 0
        self._items: OrderedDict = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    @staticmethod
    def key(prefix: tuple, target: np.ndarray, cov: np.ndarray | None) -> tuple:
        h = hashlib.sha1(np.ascontiguousarray(target).tobytes())
        if cov is not None:
            h.update(np.ascontiguousarray(cov).tobytes())
        return prefix + (target.shape, None if cov is None else cov.shape, h.hexdigest())

    def get(self, key: tuple) -> dict | None:
        f = self._items.get(key)
        if f is not None:
            self._items.move_to_end(key)
        return f

    def put(self, key: tuple, features: dict) -> None:
        if key in self._items:
            return
        size = sum(v.nbytes for v in features.values())
        if size > self.max_bytes:
            return
        self._items[key] = features
        self.nbytes += size
        while self.nbytes > self.max_bytes:
            _, old = self._items.popitem(last=False)
            self.nbytes -= sum(v.nbytes for v in old.values())

    def clear(self) -> None:
        self._items.clear()
        self.nbytes = 0


def _segment_means(c: torch.Tensor, k: int = N_SEGMENTS) -> torch.Tensor:
    """(n, T, D) context tokens -> (n, k * D): the means of k consecutive segments of the context."""
    t = c.shape[1]
    e = np.linspace(0, t, k + 1).round().astype(int)
    return torch.cat([c[:, min(a, t - 1):max(b, min(a, t - 1) + 1)].mean(1) for a, b in zip(e[:-1], e[1:])], 1)


SOURCES = ("imputer", "forecaster")


class _HookPool:
    """Pools the context tokens of every depth of the imputer (or forecaster), through forward hooks, while they are
    computed. Both networks put the context tokens first, then the query tokens."""

    def __init__(self, model: TSICL, source: str = "imputer"):
        net = getattr(model, source)
        try:
            self.blocks, self.decoder = net.tf_icl.tf_icl.blocks, net.tf_icl.decoder
        except AttributeError as e:
            raise RuntimeError(f"unexpected TS-ICL model layout ({e}): written for the TS-ICL v2 {source}") from e
        if len(self.blocks) != len(ALL) - 1:
            raise RuntimeError(f"expected {len(ALL) - 1} in-context-learning blocks, found {len(self.blocks)}")
        # covariates as extra rows of the in-context-learning blocks (TS-ICL v2), rather than inside the target's row
        self.cov_rows = bool(getattr(model, "_cov_rows", True))
        self.rows = 1          # rows per series in the blocks' batch: 1 + number of covariates (with cov_rows)
        self.length = 0        # context tokens per series (then 1 or T query tokens)
        self.out: dict = {}

    def _pool(self, name: str, Z: torch.Tensor, rows: bool) -> None:
        Z = Z.detach().float()
        if rows and self.rows > 1:
            Z = Z[0::self.rows]                     # the target rows of (batch * (1 + covariates), tokens, D)
        c = Z[:, :self.length]                      # context tokens
        f = {"ppv": (c > 0).float().mean(1), "max": c.max(1).values}
        if name in L4:
            f.update(m1=c.mean(1), m8=_segment_means(c))
        for k, v in f.items():
            self.out.setdefault(f"{name}_{k}", []).append(v.cpu())

    @contextmanager
    def attached(self) -> Generator[_HookPool, None, None]:
        handles = [
            b.register_forward_hook(
                lambda md, a, o, n=f"b{i + 1}": self._pool(n, o[0] if isinstance(o, tuple) else o, True) # type: ignore
            )
            for i, b in enumerate(self.blocks)
        ]
        handles.append(self.decoder.register_forward_pre_hook(lambda md, a: self._pool("final", a[0], False)))
        try:
            yield self
        finally:
            for h in handles:
                h.remove()


class TSICLFeatureExtractor:
    """Frozen TS-ICL imputer (or forecaster) as a feature extractor.

    Parameters
    ----------
    model : TSICL
        A loaded pipeline: its imputer reads the series.
    device : "cuda", "cpu", "mps" or None (CUDA when available, else CPU).
    mode : "cov" or "ind", for multivariate series (see the module docstring).
    max_cov : covariates per target channel in "cov" mode.
    max_len : longer series are average-pooled in time to at most max_len steps; None = the model's context limit
        (``max_context_length``: 8192 steps for the TS-ICL v2 imputer).
    tokens : tokens per forward batch (lower it if the GPU runs out of memory).
    cache : a ``FeatureCache``: the features of the series it holds are not extracted again, the others are added.
    source : "imputer" (default) or "forecaster": the network whose hidden states are pooled.
    """

    def __init__(
        self,
        model: TSICL,
        device: str | torch.device | None = None,
        mode: str = "cov",
        max_cov: int = 24,
        max_len: int | None = None,
        tokens: int = 1 << 19,
        cache: FeatureCache | None = None,
        source: str = "imputer",
    ):
        if mode not in ("cov", "ind"):
            raise ValueError(f"mode must be 'cov' or 'ind', got {mode!r}")
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        self.source = source
        self.model, self.mode, self.max_cov, self.tokens = model, mode, max_cov, tokens
        self.device = resolve_device(device)
        self.max_len_ = int(max_len or getattr(model, "max_context_length", 8192))
        self.cov_channels_: list | None = None
        self.cache = cache
        self.cache_hits_ = self.cache_lookups_ = 0     # series (x channels) found in the cache / looked up

    @torch.no_grad()
    def _channel(self, G: np.ndarray, cov: np.ndarray | None) -> dict:
        """G (n, T) target channel, cov (n, T, k) or None -> {block: (n, d)} float32."""
        T = G.shape[1]
        pool = _HookPool(self.model, self.source)
        pool.rows = 1 + (0 if cov is None or not pool.cov_rows else cov.shape[2])
        pool.length = T
        k = 1 + (0 if cov is None else cov.shape[2])
        bs = int(max(1, min(512, self.tokens // ((T + 1 if cov is None else 2 * T) * k))))
        with pool.attached(), self.model._feature_mode(query_last_only=cov is None):
            for s in range(0, len(G), bs * 8):       # chunks of a few batches: bounded host memory
                x = torch.from_numpy(G[s:s + bs * 8])
                c = None if cov is None else torch.from_numpy(cov[s:s + bs * 8])
                if self.source == "forecaster":     # past-only covariates; the forecast itself is not used
                    self.model.forecast(inputs=x, covars=c, prediction_length=1, batch_size=bs,
                                        device=self.device, tta="none", squeeze_output=False)
                else:
                    self.model.impute(inputs=x, covars=c, batch_size=bs, device=self.device)
        o = {k: torch.cat(v).numpy() for k, v in pool.out.items()}
        return {"G": np.concatenate([o[f"{d}_m1"] for d in L4], 1),
                "P": np.concatenate([o[f"{d}_m8"] for d in L4], 1),
                "A": np.concatenate([o[f"{d}_{k}"] for d in ALL for k in ("ppv", "max")], 1),
                "LAST": o["final_m1"]}

    def _channel_cached(self, G: np.ndarray, cov: np.ndarray | None) -> dict:
        """`_channel` through the cache: only the series it does not hold go through the model."""
        if self.cache is None:
            return self._channel(G, cov)
        prefix = (str(self.model.inference_dtype), self.device.type)
        if self.source != "imputer":
            prefix += (self.source,)
        keys = [FeatureCache.key(prefix, G[i], None if cov is None else cov[i]) for i in range(len(G))]
        found = [self.cache.get(k) for k in keys]
        miss = [i for i, f in enumerate(found) if f is None]
        self.cache_lookups_ += len(G)
        self.cache_hits_ += len(G) - len(miss)
        if miss:
            new = self._channel(np.ascontiguousarray(G[miss]), None if cov is None else np.ascontiguousarray(cov[miss]))
            for j, i in enumerate(miss):
                found[i] = {k: v[j].copy() for k, v in new.items()}
                self.cache.put(keys[i], found[i])   # type: ignore[arg-type]
        return {k: np.stack([f[k] for f in found]) for k in found[0]}   # type: ignore[index]

    # ------------------------------------------------------------------------------------------------ public API
    def fit(self, X) -> TSICLFeatureExtractor:
        """Choose the covariates of each channel ("cov" mode) on the training series. Nothing else is fitted."""
        kind, Xc = to_collection(X)
        if kind == "multi" and self.mode == "cov":
            self.cov_channels_ = [covariate_channels(Xc, c, self.max_cov) for c in range(Xc.shape[1])] #type: ignore
        else:
            self.cov_channels_ = None
        return self

    def transform(self, X) -> FeatureBlocks:
        """Feature blocks of X: a (n, T) array or a list of 1-D series (univariate, lengths may differ, NaN allowed),
        or a (n, C, T) array (multivariate, equal lengths, NaN interpolated)."""
        kind, Xc = to_collection(X)
        if kind == "uni":
            C = [clean(x) for x in Xc]
            out: dict = {}
            lens = np.array([len(c) for c in C])
            for L in np.unique(lens):                   # one call per length
                idx = np.where(lens == L)[0]
                G = pool_time(np.stack([C[j] for j in idx]), self.max_len_).astype(np.float32)
                for k, v in self._channel_cached(np.ascontiguousarray(G), None).items():
                    out.setdefault(k, np.zeros((len(C), 1, v.shape[1]), np.float32))[idx, 0] = v
            return FeatureBlocks(out)
        out = {}
        n, nc = len(Xc), Xc.shape[1] #type: ignore
        for c, f in self.iter_channels(Xc):
            for k, v in f.items():
                out.setdefault(k, np.zeros((n, nc, v.shape[1]), np.float32))[:, c] = v
        return FeatureBlocks(out)

    def iter_channels(self, X) -> Iterator[tuple[int, dict]]:
        """(channel, {block: (n, d) float32}) for each channel of X, one at a time: only one channel's features are in
        memory (``classifier.block_kernels`` builds the kernels from it, for series with many channels). A univariate
        collection is one channel."""
        kind, Xc = to_collection(X)
        if kind == "uni":
            yield 0, {k: v[:, 0] for k, v in self.transform(Xc).blocks.items()}
            return
        Xp = np.ascontiguousarray(pool_time(Xc, self.max_len_), dtype=np.float32) #type: ignore
        nc = Xp.shape[1]
        cov_mode = self.mode == "cov" and nc > 1
        if cov_mode and (self.cov_channels_ is None or len(self.cov_channels_) != nc):
            raise RuntimeError("call fit(X_train) first: the covariates of each channel are chosen on the training series")
        for c in range(nc):
            cov = np.ascontiguousarray(Xp[:, self.cov_channels_[c]].transpose(0, 2, 1)) if cov_mode else None #type: ignore
            yield c, self._channel_cached(np.ascontiguousarray(Xp[:, c]), cov)

    def fit_transform(self, X) -> FeatureBlocks:
        return self.fit(X).transform(X)
