"""Imputation with `replace_by_gt=True` queries only the missing steps (`TSICL._query_missing_index`): the same
output as querying the whole grid (`TSICL_QUERY_MISSING=0`), with fewer tokens."""
from pathlib import Path

import pytest
import torch

from tsicl import TSICL

from .test_chunking import v2_ckpt  # noqa: F401 (fixture: a small random v2 checkpoint)

CPU = torch.device("cpu")
DUMMY = Path(__file__).parent / "tsicl-dummy.ckpt"


def _data(n: int = 5, T: int = 200, C: int = 0, V: int = 1, seed: int = 0):
    """n targets (n, T) or (n, T, V), different NaN counts per row (one row without NaN), C covariates
    (n, C, T, 1) with a few NaNs."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, T, V, generator=g).cumsum(1)
    for i in range(n):
        x[i, torch.rand(T, generator=g) < 0.05 * (i + 1)] = float("nan")
    x[1] = torch.randn(T, V, generator=g)                       # no missing value
    x[3, 40:90, 0] = float("nan")                                  # a block
    cov = None
    if C:
        cov = torch.randn(n, C, T, 1, generator=g).cumsum(2)
        cov[torch.rand(cov.shape, generator=g) < 0.05] = float("nan")
    return (x[..., 0] if V == 1 else x), cov


def _impute(model, x, cov, flag, monkeypatch, **kw):
    monkeypatch.setenv("TSICL_QUERY_MISSING", flag)
    return model.impute(x, covars=cov, replace_by_gt=True, device=CPU, **kw)


CASES = {
    "univariate": (dict(), dict()),
    "covariates": (dict(C=3), dict()),
    "covariates, sign_flip, normalized": (dict(C=2), dict(sign_flip=True, denormalize=False)),
    "multivariate target": (dict(V=3), dict()),
    "covariates, tta=all": (dict(C=2), dict(tta="all")),
}


@pytest.mark.parametrize("case", list(CASES))
def test_same_output_as_whole_grid(v2_ckpt: Path, case: str, monkeypatch):   # noqa: F811
    data_kw, call_kw = CASES[case]
    x, cov = _data(**data_kw)
    model = TSICL(model_path=str(v2_ckpt), token_budget=None)
    p_ref, q_ref = _impute(model, x, cov, "0", monkeypatch, **call_kw)
    p_new, q_new = _impute(model, x, cov, "1", monkeypatch, **call_kw)
    assert q_new.shape == q_ref.shape
    assert torch.allclose(q_new, q_ref, atol=1e-5, rtol=1e-5), (q_new - q_ref).abs().max()
    assert torch.allclose(p_new, p_ref, atol=1e-5, rtol=1e-5)


def test_same_output_v1_checkpoint(monkeypatch):
    """Covariates read by cross-attention (v1 layout, the dummy checkpoint): the same output too."""
    x, cov = _data(C=2)
    model = TSICL(model_path=str(DUMMY), token_budget=None)
    _, q_ref = _impute(model, x, cov, "0", monkeypatch)
    _, q_new = _impute(model, x, cov, "1", monkeypatch)
    assert torch.allclose(q_new, q_ref, atol=1e-5, rtol=1e-5)


def test_observed_steps_keep_their_values(v2_ckpt: Path, monkeypatch):   # noqa: F811
    x, cov = _data(C=2)
    model = TSICL(model_path=str(v2_ckpt), token_budget=None)
    point, q = _impute(model, x, cov, "1", monkeypatch)                  # (n, T), (n, T, Q)
    observed = ~torch.isnan(x)
    assert torch.allclose(point[observed], x[observed], atol=1e-5)
    assert torch.allclose(q[observed], x[observed][:, None].expand(-1, q.shape[-1]), atol=1e-5)
    assert torch.isfinite(q).all()                                       # every missing step imputed


def _query_tokens(model: TSICL) -> list[int]:
    """Sequence length (context + queries) of every call of the imputer's first ICL block."""
    seen: list[int] = []
    model.imputer.tf_icl.tf_icl.blocks[0].register_forward_hook(
        lambda m, a, kw, o: seen.append(kw["q"].shape[1]), with_kwargs=True)
    return seen


def test_only_missing_steps_are_queried(v2_ckpt: Path, monkeypatch):   # noqa: F811
    """The batch queries its largest number of missing steps, not the whole grid; `replace_by_gt=False` still
    queries the whole grid (its outputs at the observed steps are returned)."""
    x, cov = _data(C=2)
    T = x.shape[1]
    model = TSICL(model_path=str(v2_ckpt), token_budget=None)
    model.imputer.tf_icl.fast_inference = False                  # the reference path calls the blocks' forward
    seen = _query_tokens(model)
    _impute(model, x, cov, "1", monkeypatch)
    context = T - int(torch.isnan(x).sum(1).min())                 # rows padded to the batch's longest context
    assert seen and max(seen) == context + int(torch.isnan(x).sum(1).max()) < context + T

    seen.clear()
    monkeypatch.setenv("TSICL_QUERY_MISSING", "1")
    model.impute(x, covars=cov, replace_by_gt=False, device=CPU)
    assert max(seen) == context + T


def test_token_count(v2_ckpt: Path):   # noqa: F811
    model = TSICL(model_path=str(v2_ckpt))
    assert model._forward_seq_len(100, False, 0, False) == 200
    assert model._forward_seq_len(100, False, 0, True, max_missing=10) == 110
    assert model._forward_seq_len(100, False, 0, False, max_missing=0) == 101      # at least one query
    assert model._forward_seq_len(100, False, 0, False, max_missing=500) == 200


def test_index_missing_first_in_time_order():
    x = torch.tensor([[1.0, float("nan"), 2.0, float("nan"), 3.0],
                      [float("nan"), 1.0, 2.0, 3.0, 4.0]])[..., None]
    index = TSICL._query_missing_index(x)
    assert index.tolist() == [[1, 3], [0, 1]]                     # row 2: its missing step, then an observed one
    assert TSICL._query_missing_index(torch.full((1, 4, 1), float("nan"))) is None   # all missing: whole grid
