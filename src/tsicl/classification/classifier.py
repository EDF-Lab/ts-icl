"""Time series classifier on the frozen TS-ICL imputer: kernel ridge on standardized feature blocks.

Every block (G, P, A, LAST, MiniRocket) is standardized on the training set and divided by sqrt(its dimension), so
that its linear kernel has a diagonal of about 1; for multivariate series a block's kernel is the mean of its
per-channel kernels. Kernels of several blocks are mixed by weighted averages:

The three modes, representations (a), (b), (c) of the TS-ICL v2 technical report:

- ``last``: (a) the last layer's mean token alone (the usual frozen-embedding baseline)
- ``combined``: (b) combined layers: ``TS = (dG * G + dP * P + a_weight * dA * A) / (dG + dP + a_weight * dA)``
  (``d`` = block dimension)
- ``auto``: (c) combined layers + random convolutions: ``C = (TS + MiniRocket) / 2``, unless one of ``G``, ``P``, ``A``,
  ``MiniRocket`` or ``TS`` alone has a leave-one-out training accuracy higher by at least ``max(3 series, 5 % of
  the training set)``: then that one (default; the choice is in ``pick_``)

The only fitted parts are the scalers, MiniRocket's quantiles and the ridge; alpha and the ``auto`` choice use the
exact leave-one-out on the training set. The test set is never used for any choice.

MiniRocket (``auto`` mode only) comes from ``aeon`` (a dependency of tsicl), imported when needed.

Many channels: the features of all the channels (n x C x 32k values) may not fit in memory (DuckDuckGeese, PEMS-SF).
The kernels only need one channel at a time: ``block_kernels`` extracts the channels one by one, standardizes each on
the training series and adds its kernel to the mean, then ``fit`` / ``score`` take these kernels (``kernels=``) in
place of the features. Same kernels as from the features, up to the order of the sums.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import numpy as np
import torch

from .data import fixed_length, pad_min_length, to_collection
from .features import FeatureBlocks, FeatureCache, TSICLFeatureExtractor
from .ridge import ALPHAS, fit_kernel_ridge, one_vs_rest

if TYPE_CHECKING:
    from ..pipeline import TSICL

MODES = ("last", "combined", "auto")
NEEDS_MR = ("auto",)


class _Block:
    """One standardized block: per-channel mean / scale on the train, the scaled train features kept for kernels."""

    def __init__(self, V: np.ndarray):                 # V (n, C, d)
        V = V.astype(np.float64)
        self.mu = V.mean(0)
        sd = V.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)            # zero-variance features: scale 1 (as scikit-learn)
        self.dim = V.shape[2]
        self.Z = self.scale(V)

    def scale(self, V):
        return np.nan_to_num((V.astype(np.float64) - self.mu) / self.sd) / np.sqrt(self.dim)

    def kernel(self, V=None):
        """Mean over channels of Z_c Z_train_c^T: train kernel (V None) or test-train kernel."""
        Z = self.Z if V is None else self.scale(V)
        return np.einsum("icd,jcd->ij", Z, self.Z) / Z.shape[1]


@dataclass
class BlockKernels:
    """Kernels of the feature blocks, standardized on the training series: train[name] (n_train, n_train),
    test[name] (n_test, n_train), dims[name] the block's dimension (per channel)."""
    train: dict
    test: dict
    dims: dict


def block_kernels(extractor: TSICLFeatureExtractor, X, train_idx, test_idx,
                  blocks=("G", "P", "A", "LAST")) -> BlockKernels:
    """The kernels of `_Block` for the series X[train_idx] (train) and X[test_idx] (test), built channel by channel
    (``extractor.iter_channels``): only one channel's features are in memory. The extractor must be fitted on the
    training series. The features of the other series of X are not extracted."""
    train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
    rows = np.concatenate([train_idx, test_idx])
    kind, Xc = to_collection(X)
    Xs = [Xc[i] for i in rows] if kind == "uni" else Xc[rows]
    ntr = len(train_idx)
    Ktr = {k: np.zeros((ntr, ntr)) for k in blocks}
    Kte = {k: np.zeros((len(test_idx), ntr)) for k in blocks}
    dims: dict = {}
    nc = 0
    for _, f in extractor.iter_channels(Xs):
        nc += 1
        for k in blocks:
            V = f[k].astype(np.float64)                     # (n, d)
            mu, sd = V[:ntr].mean(0), V[:ntr].std(0)
            Z = np.nan_to_num((V - mu) / np.where(sd > 0, sd, 1.0)) / np.sqrt(V.shape[1])
            Ktr[k] += Z[:ntr] @ Z[:ntr].T
            Kte[k] += Z[ntr:] @ Z[:ntr].T
            dims[k] = V.shape[1]
        del f
    return BlockKernels({k: v / nc for k, v in Ktr.items()}, {k: v / nc for k, v in Kte.items()}, dims)


class TSICLClassifier:
    """Frozen TS-ICL imputer + kernel ridge.

    Parameters
    ----------
    variant : "auto" (default), "combined" or "last".
    model : a loaded ``TSICL`` pipeline, used when no ``extractor`` is given.
    extractor : a ``TSICLFeatureExtractor`` (shared between classifiers to extract once).
    mode : "cov" or "ind" for multivariate series (see ``features.py``).
    a_weight : weight of the PPV/max block A in the TS-ICL kernel, times its share by dimension (2: doubled, the better
        choice on the UCR archive).
    device : device of the frozen model.
    random_state : seed of MiniRocket.
    """

    def __init__(
        self,
        variant: str = "auto",
        model: TSICL | None = None,
        extractor: TSICLFeatureExtractor | None = None,
        mode: str = "cov",
        a_weight: float = 2.0,
        device: torch.device | str | None = None,
        random_state: int = 0,
        alphas = ALPHAS,
        margin = (3, 0.05)
    ):
        if variant not in MODES:
            raise ValueError(f"variant must be one of {MODES}, got {variant!r}")
        self.variant, self.a_weight, self.random_state, self.alphas, self.margin = variant, a_weight, random_state, alphas, margin
        if extractor is None and model is None:
            raise ValueError("give a loaded TSICL `model` or a TSICLFeatureExtractor `extractor`")
        self.extractor = extractor if extractor is not None else TSICLFeatureExtractor(model, device=device, mode=mode) #type: ignore

    # -------------------------------------------------------------------------------------------- helpers
    def _raw(self, X):
        """Raw series for MiniRocket: (n, L) univariate (padded / cut to the train length) or (n, C, T)."""
        kind, Xc = to_collection(X)
        if kind == "uni":
            R = fixed_length(Xc, getattr(self, "mr_len_", None))[:, None] #type: ignore
        else:
            R = Xc
        return pad_min_length(R.astype(np.float32)) #type: ignore

    def _kernels(
        self,
        F: FeatureBlocks | None,
        M: np.ndarray | None,
        train: bool,
        kernels: BlockKernels | None = None
    ) -> dict:
        """Kernels of the single blocks (train kernel, or test-train kernel); the TS-ICL blocks from `kernels` when
        the classifier was fitted on kernels."""
        K = {}
        for name, blk in self.blocks_.items():
            V = None if train else (M if name == "M" else F.blocks[name])
            K[name] = blk.kernel(V)
        if self.from_kernels_:
            if kernels is None:
                raise ValueError("fitted on kernels: give the test kernels (kernels=) of the same block_kernels call")
            K.update({k: (kernels.train if train else kernels.test)[k] for k in self.ts_blocks_})
        return K

    def _mix(self, K: dict) -> dict:
        d = self.dims_
        out = dict(K)
        if "G" in K:
            w = {"G": d["G"], "P": d["P"], "A": self.a_weight * d["A"]}
            out["TS"] = sum(w[k] * K[k] for k in w) / sum(w.values())
        if "M" in K and "TS" in out:
            out["C"] = (out["TS"] + K["M"]) / 2
        return out

    # -------------------------------------------------------------------------------------------- fit / predict
    def fit(self, X, y, features: FeatureBlocks | None = None, kernels: BlockKernels | None = None):
        """X: a (n, T) array or a list of 1-D series (univariate), or a (n, C, T) array (multivariate).
        features: the extractor's output for X, to skip the model (``extractor.fit_transform(X)``).
        kernels: ``block_kernels(extractor, ...)`` with X as its training series, in place of the features (many
        channels); then ``predict`` / ``score`` need the same `kernels` too."""
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("at least two classes are needed")
        Y = one_vs_rest(y, self.classes_)
        self.blocks_ = {}
        self.ts_blocks_ = ("LAST",) if self.variant == "last" else ("G", "P", "A")
        self.from_kernels_ = kernels is not None
        if self.from_kernels_:
            if len(kernels.train[self.ts_blocks_[0]]) != len(y):
                raise ValueError("kernels: their training series are not X")
            self.dims_ = {k: kernels.dims[k] for k in self.ts_blocks_}
        else:
            if features is None:
                features = self.extractor.fit_transform(X)
            elif self.extractor.cov_channels_ is None:
                self.extractor.fit(X)
            for k in self.ts_blocks_:
                self.blocks_[k] = _Block(features.blocks[k])
            self.dims_ = {k: b.dim for k, b in self.blocks_.items()}
        if self.variant in NEEDS_MR:
            try:
                from aeon.transformations.collection.convolution_based import MiniRocket
            except ImportError as e:
                raise ImportError("the 'auto' variant needs MiniRocket from aeon, a dependency of tsicl: "
                                  "reinstall tsicl (or use variant='combined' / 'last')") from e
            kind, Xc = to_collection(X)
            self.mr_len_ = max(len(x) for x in Xc) if kind == "uni" else None
            R = self._raw(X)
            self.minirocket_ = MiniRocket(random_state=self.random_state).fit(R)
            self.blocks_["M"] = _Block(np.asarray(self.minirocket_.transform(R), np.float32)[:, None])
            self.dims_["M"] = self.blocks_["M"].dim
        K = self._mix(self._kernels(None, None, train=True, kernels=kernels))

        fits = {}

        def fit(k):
            if k not in fits:
                fits[k] = fit_kernel_ridge(K[k], Y, self.alphas)
            return fits[k]

        main = {"combined": "TS", "last": "LAST"}
        if self.variant == "auto":
            loo = {k: fit(k).loo_accuracy for k in ("C", "G", "P", "A", "M", "TS")}
            best = max(loo, key=loo.get)  #type: ignore
            n = len(y)
            gain = (loo[best] - loo["C"]) * n
            self.pick_ = best if gain >= max(self.margin[0], self.margin[1] * n) - 1e-9 else "C"
            self.loo_accuracies_ = loo
        else:
            self.pick_ = main[self.variant]
        self.ridge_ = fit(self.pick_)
        return self

    def decision_function(
        self,
        X,
        features: FeatureBlocks | None = None,
        kernels: BlockKernels | None = None
    ) -> np.ndarray:
        """(n, n_classes) ridge scores. Fitted on kernels: `kernels` of the same ``block_kernels`` call, X its test
        series."""
        F = None
        if not self.from_kernels_:
            F = features if features is not None else self.extractor.transform(X)
        elif kernels is not None and len(kernels.test[self.ts_blocks_[0]]) != len(X):
            raise ValueError("kernels: their test series are not X")
        M = None
        if "M" in self.blocks_:
            M = np.asarray(self.minirocket_.transform(self._raw(X)), np.float32)[:, None]
        K = self._mix(self._kernels(F, M, train=False, kernels=kernels))
        return self.ridge_.decision_function(K[self.pick_])

    def predict(self, X, features: FeatureBlocks | None = None, kernels: BlockKernels | None = None) -> np.ndarray:
        return self.classes_[self.decision_function(X, features, kernels).argmax(1)]

    def score(self, X, y, features: FeatureBlocks | None = None, kernels: BlockKernels | None = None) -> float:
        return float((self.predict(X, features, kernels) == np.asarray(y)).mean())


# feature values per series and channel for a hidden size D: G (4 D), P (32 D), A (26 D), LAST (D)
VALUES_PER_DIM = 4 + 32 + 26 + 1


def memory_estimate_gb(n_series: int, n_channels: int, hidden: int = 512) -> float:
    """Host memory of the features of `n_series` series (float32) and of a classifier's standardized copy (float64):
    a rough estimate, to decide between features and kernels built channel by channel."""
    return n_series * n_channels * VALUES_PER_DIM * hidden * (4 + 8) / 1e9


def classify(
    model: TSICL,
    train_inputs,
    train_labels,
    test_inputs,
    variant: str | List[str] = "auto",
    multivariate: str = "cov",
    max_cov: int = 24,
    max_len: int | None = None,
    device: torch.device | str | None = None,
    random_state: int = 0,
    cache_gb: float | None = 4.0,
    stream_above_gb: float | None = 8.0,
) -> dict:
    """`TSICL.classify`: {variant: (labels, scores, info)} for each variant of `variant` (a name or a list of names),
    from one feature extraction (or one set of kernels) shared by all of them."""
    variants = [variant] if isinstance(variant, str) else list(variant)
    for v in variants:
        if v not in MODES:
            raise ValueError(f"variant must be one of {MODES}, got {v!r}")
    y = np.asarray(train_labels)
    kind_tr, Xtr = to_collection(train_inputs)
    kind_te, Xte = to_collection(test_inputs)
    if kind_tr != kind_te:
        raise ValueError(f"train series are {kind_tr}variate, test series {kind_te}variate")
    if len(Xtr) != len(y):
        raise ValueError(f"{len(Xtr)} train series but {len(y)} labels")
    if kind_tr == "uni":
        X = Xtr + Xte
    else:
        if Xtr.shape[1:] != Xte.shape[1:]:  # type: ignore[union-attr]
            raise ValueError(f"train series {Xtr.shape[1:]} and test series {Xte.shape[1:]} differ in shape")  # type: ignore[union-attr]
        X = np.concatenate([Xtr, Xte])
    itr, ite = np.arange(len(Xtr)), len(Xtr) + np.arange(len(Xte))

    n_channels = 1 if kind_tr == "uni" else X.shape[1]  # type: ignore[union-attr]
    stream = (kind_tr == "multi" and stream_above_gb is not None
              and memory_estimate_gb(len(X), n_channels) > stream_above_gb)
    cache = None
    if cache_gb and not stream:                      # streamed: the features are dropped channel by channel
        cache = model._feature_cache
        if cache is None:
            cache = model._feature_cache = FeatureCache(cache_gb) # type: ignore
        cache.max_bytes = int(cache_gb * 2 ** 30)

    extractor = TSICLFeatureExtractor(model, device=device, mode=multivariate, max_cov=max_cov, max_len=max_len,
                                      cache=cache)
    extractor.fit(Xtr)                               # covariates of each channel chosen on the train series
    if stream:
        kernels, features = block_kernels(extractor, X, itr, ite), None
    else:
        kernels, features = None, extractor.transform(X)

    out = {}
    for v in variants:
        clf = TSICLClassifier(v, extractor=extractor, random_state=random_state)
        if stream:
            clf.fit(Xtr, y, kernels=kernels)
            scores = clf.decision_function(Xte, kernels=kernels)
        else:
            clf.fit(Xtr, y, features=features[itr])  # type: ignore[index]
            scores = clf.decision_function(Xte, features=features[ite])  # type: ignore[index]
        info = {
            "pick": clf.pick_,
            "loo_accuracies": getattr(clf, "loo_accuracies_", None),
            "streamed": stream,
            "cached": extractor.cache_hits_ / max(1, extractor.cache_lookups_) if cache is not None else 0.0,
            "cov_channels": extractor.cov_channels_,
        }
        out[v] = (clf.classes_[scores.argmax(1)], scores, info)
    return out
