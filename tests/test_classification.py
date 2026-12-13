"""Classification (tsicl.classification, TSICL.classify / extract_features).

Ridge and classifier logic on synthetic features (no model), then the pipeline on the dummy checkpoint (random
weights, the TS-ICL layout): feature shapes, classify, and the pipeline left as it was.
"""
import numpy as np
import pytest
import torch

from tsicl import TSICL
from tsicl.classification import FeatureBlocks, TSICLClassifier
from tsicl.classification.ridge import fit_kernel_ridge, one_vs_rest

DUMMY_CKPT = "tests/tsicl-dummy.ckpt"
CPU = torch.device("cpu")


# ---------------------------------------------------------------------------------------------------- kernel ridge

def _refit(Z, Y, a):
    """Explicit primal ridge with intercept (features already centered on the train)."""
    ym = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (Y - ym))
    return W, ym


def test_leave_one_out_is_exact():
    rng = np.random.default_rng(0)
    n, d = 30, 12
    Z = rng.normal(size=(n, d))
    y = rng.integers(0, 3, n)
    Y = one_vs_rest(y, np.unique(y))
    fit = fit_kernel_ridge(Z @ Z.T, Y, alphas=[0.5])
    hits = 0
    for i in range(n):                                  # brute-force leave-one-out at the same alpha
        m = np.arange(n) != i
        Zi = Z[m] - Z[m].mean(0)
        W, ym = _refit(Zi, Y[m], 0.5)
        hits += int(((Z[i] - Z[m].mean(0)) @ W + ym).argmax() == Y[i].argmax())
    # the kernel form keeps the features of the full train (not re-centered per fold): equal up to that centering
    assert abs(fit.loo_accuracy - hits / n) <= 2 / n


def test_fit_matches_primal_ridge():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(40, 8))
    Z -= Z.mean(0)
    Y = one_vs_rest(rng.integers(0, 2, 40), np.array([0, 1]))
    fit = fit_kernel_ridge(Z @ Z.T, Y, alphas=[2.0])
    W, ym = _refit(Z, Y, 2.0)
    Zt = rng.normal(size=(5, 8))
    np.testing.assert_allclose(fit.decision_function(Zt @ Z.T), Zt @ W + ym, rtol=1e-8, atol=1e-8)


# ---------------------------------------------------------------------------------------- classifier, no model

def _synthetic(n, C=1, T=40, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, C, T)).astype(np.float32) + y[:, None, None] * np.sin(np.linspace(0, 6, T))
    F = FeatureBlocks({"G": rng.normal(size=(n, C, 16)).astype(np.float32) + y[:, None, None],
                       "P": rng.normal(size=(n, C, 64)).astype(np.float32),
                       "A": rng.normal(size=(n, C, 26)).astype(np.float32) + 0.5 * y[:, None, None],
                       "LAST": rng.normal(size=(n, C, 8)).astype(np.float32) + y[:, None, None]})
    return (X[:, 0] if C == 1 else X), y, F


class _NoModel:
    """Extractor stand-in: the features are always passed explicitly."""
    cov_channels_ = []

    def fit(self, X):
        return self


@pytest.mark.parametrize("variant", ["last", "combined", "auto"])
@pytest.mark.parametrize("C", [1, 3])
def test_variants(variant, C):
    if variant == "auto":
        pytest.importorskip("aeon")
    X, y, F = _synthetic(60, C)
    clf = TSICLClassifier(variant, extractor=_NoModel()).fit(X[:40], y[:40], features=F[:40])
    p = clf.predict(X[40:], features=F[40:])
    assert p.shape == (20,) and set(p) <= set(y)
    assert clf.score(X[40:], y[40:], features=F[40:]) > 0.7          # the label is in G / A / LAST / the series
    if variant == "auto":
        assert clf.pick_ in ("C", "G", "P", "A", "M", "TS")


def test_univariate_list_of_unequal_lengths():
    X, y, F = _synthetic(30)
    Xl = [x[: 30 + (i % 7)] for i, x in enumerate(X)]                   # lengths 30..36
    clf = TSICLClassifier("combined", extractor=_NoModel()).fit(Xl[:20], y[:20], features=F[:20])
    assert clf.predict(Xl[20:], features=F[20:]).shape == (10,)


def test_classifier_needs_a_model_or_an_extractor():
    with pytest.raises(ValueError):
        TSICLClassifier("combined")


# ------------------------------------------------------------------------------------- pipeline, dummy weights

@pytest.fixture(scope="module")
def model() -> TSICL:
    return TSICL(model_path=DUMMY_CKPT)


D = 512
EXPECTED_DIMS = {"G": 4 * D, "P": 4 * 8 * D, "A": 13 * 2 * D, "LAST": D}


@pytest.mark.parametrize("inputs, C", [
    (np.random.default_rng(0).normal(size=(5, 48)), 1),                                         # (n, T)
    ([np.random.default_rng(1).normal(size=L) for L in (30, 41, 30)], 1),                       # unequal lengths
    ([np.r_[np.random.default_rng(2).normal(size=20), np.nan, np.random.default_rng(3).normal(size=19)]] * 2, 1),
    (np.random.default_rng(4).normal(size=(3, 2, 36)), 2),                                      # multivariate
])
@pytest.mark.parametrize("multivariate", ["cov", "ind"])
def test_extract_features_shapes(model, inputs, C, multivariate):
    F = model.extract_features(inputs, multivariate=multivariate, device=CPU)
    assert set(F.blocks) == set(EXPECTED_DIMS)
    for name, d in EXPECTED_DIMS.items():
        assert F.blocks[name].shape == (len(inputs), C, d)
        assert np.isfinite(F.blocks[name]).all()


@pytest.mark.parametrize("C", [1, 2])
def test_extract_features_from_the_forecaster(model, C):
    """source="forecaster": same blocks, other values (the forecaster's weights), hooks removed afterwards."""
    x = np.random.default_rng(5).normal(size=(3, 40) if C == 1 else (3, C, 40))
    F = model.extract_features(x, device=CPU, source="forecaster").blocks
    I = model.extract_features(x, device=CPU).blocks
    for name, d in EXPECTED_DIMS.items():
        assert F[name].shape == (3, C, d) and np.isfinite(F[name]).all()
    assert not np.allclose(F["G"], I["G"])
    net = model.forecaster.tf_icl
    assert all(not b._forward_hooks for b in net.tf_icl.blocks) and not net.decoder._forward_pre_hooks
    with pytest.raises(ValueError):
        model.extract_features(x, device=CPU, source="decoder")


@pytest.mark.parametrize("variant", ["last", "combined"])
@pytest.mark.parametrize("C", [1, 2])
def test_classify(model, variant, C):
    rng = np.random.default_rng(0)
    shape = (12, 40) if C == 1 else (12, C, 40)
    y = np.array(["a", "b", "c"] * 4)
    labels, scores = model.classify(rng.normal(size=shape), y, rng.normal(size=(5,) + shape[1:]),
                                    variant=variant, return_scores=True, device=CPU)
    assert labels.shape == (5,) and set(labels) <= {"a", "b", "c"}
    assert scores.shape == (5, 3)


def test_pipeline_left_as_it_was(model):
    """extract_features attaches hooks, turns off detrending and queries one point: all undone afterwards."""
    x = torch.randn(3, 60)
    x[:, 20:30] = torch.nan
    before = model.impute(x, device=CPU)[0].clone()
    threshold, query_last_only = model.detrend_threshold, model._query_last_only
    model.extract_features(np.random.default_rng(0).normal(size=(4, 50)), device=CPU)
    model.classify(np.random.default_rng(1).normal(size=(6, 50)), [0, 1] * 3,
                   np.random.default_rng(2).normal(size=(2, 50)), variant="combined", device=CPU)
    assert torch.equal(model.impute(x, device=CPU)[0], before)
    assert model.detrend_threshold == threshold and model._query_last_only == query_last_only
    imp = model.imputer.tf_icl
    assert all(not b._forward_hooks for b in imp.tf_icl.blocks) and not imp.decoder._forward_pre_hooks


def test_restored_after_an_error(model):
    """The extraction context is undone even when the extraction fails."""
    threshold = model.detrend_threshold
    with pytest.raises(RuntimeError), model._feature_mode():
        raise RuntimeError("inside")
    assert model.detrend_threshold == threshold and model._query_last_only is False


# ---------------------------------------------------------------------------------------- classify, self-contained

@pytest.mark.parametrize("C", [1, 3])
def test_classify_cache_variants_and_streaming(model, C):
    """Several variants in one call; a second call on the same series (another split) reads every feature from the
    cache and gives the same scores as without it; streamed kernels (multivariate) give the same scores too."""
    rng = np.random.default_rng(0)
    shape = (16, 40) if C == 1 else (16, C, 40)
    X, y = rng.normal(size=shape).astype(np.float32), np.array([0, 1] * 8)
    itr, ite = np.arange(12), np.arange(12, 16)
    model.clear_feature_cache()
    kw = dict(variant=["last", "combined"], return_scores=True, return_info=True, device=CPU)
    first = model.classify(X[itr], y[itr], X[ite], **kw)
    assert set(first) == {"last", "combined"}
    assert first["combined"][2]["cached"] == 0.0 and first["combined"][2]["pick"] == "TS"

    # another split of the same series: all cached, scores as computed without the cache
    jtr, jte = np.arange(4, 16), np.arange(4)
    cached = model.classify(X[jtr], y[jtr], X[jte], **kw)
    fresh = model.classify(X[jtr], y[jtr], X[jte], cache_gb=None, **kw)
    for v in ("last", "combined"):
        assert cached[v][2]["cached"] == 1.0 and fresh[v][2]["cached"] == 0.0
        np.testing.assert_allclose(cached[v][1], fresh[v][1], rtol=1e-6, atol=1e-6)

    if C > 1:
        streamed = model.classify(X[jtr], y[jtr], X[jte], stream_above_gb=0.0, **kw)
        for v in ("last", "combined"):
            assert streamed[v][2]["streamed"]
            np.testing.assert_allclose(streamed[v][1], fresh[v][1], rtol=1e-6, atol=1e-6)

    # one variant: labels alone, as before
    labels = model.classify(X[itr], y[itr], X[ite], variant="last", device=CPU)
    assert isinstance(labels, np.ndarray) and labels.shape == (4,)
    model.clear_feature_cache()
    assert len(model._feature_cache) == 0


def test_feature_cache_bounded():
    from tsicl.classification import FeatureCache
    cache = FeatureCache(max_gb=3 * 400 / 2 ** 30)            # room for three entries of 400 bytes
    for i in range(5):
        cache.put(("k", i), {"G": np.zeros(100, np.float32)})
    assert len(cache) == 3 and cache.get(("k", 0)) is None and cache.get(("k", 4)) is not None
