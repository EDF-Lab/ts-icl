"""Model-free test-time adaptation (TTA): presets, config reading and categorical encoding.

The operations on the forecast are applied by `TSICL.forecast` and `TSICL.impute` themselves: argument `tta=`
(none / lite / all) and the options `sign_flip`, `sort_quantiles`, `clip_nonnegative`, `integer_round`, each
overriding the preset (`pipeline_options`). cat_encoding acts on dataframe columns before the model and is left to
the caller (fev-bench, with `target_encode` and `target_mean`).

  cat_encoding    a categorical covariate (dropped otherwise: the model only takes numbers) becomes the smoothed mean
                  of the target at the context steps where each category is active,
                      e(c) = (lam * mu + sum_{t in I_c} z_t) / (lam + |I_c|),   lam = 1,
                  z_t = target at step t (mean over the target variates), mu = its mean over the context; a category
                  unseen in the context (future of a known covariate) gets mu.
  sign_flip       the forecast is averaged with the mapped-back forecast of the negated input (target and every
                  covariate negated):  y_q = (F_q(x) - F_{1-q}(-x)) / 2.  The pipeline runs both in one batch (twice
                  the rows) over the head's symmetric levels, so any requested levels work.
  sort_quantiles  the head's quantiles of every step in ascending order (the pinball head can cross them), in each
                  branch of the sign flip before the average.
  clip_nonneg     max(0, q) for the series whose context (as the model reads it) has no negative value.
  round_int       round(q) for the series whose context is integer-valued.

Presets: none, all (the five above), lite (all but sign_flip: one forward pass).
The pipeline default is lite.

Contents: the presets (`KEYS`, `OFF`, `ALL`, `LITE`, `PRESETS`), `pipeline_options` (options of the pipeline),
`read` (options of a benchmark config, `tta` and `tta_<key>`), `target_encode` / `target_mean` (cat_encoding).
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

KEYS = ("cat_encoding", "sign_flip", "sort_quantiles", "clip_nonneg", "round_int")
OFF = dict.fromkeys(KEYS, False)
ALL = dict.fromkeys(KEYS, True)
LITE = dict(ALL, sign_flip=False) #type: ignore
PRESETS = {"none": OFF, "null": OFF, "false": OFF, "all": ALL, "true": ALL, "lite": LITE}

# options of `TSICL.forecast` / `TSICL.impute` set by the `tta` presets (keys of `tsicl.utils.tta`): cat_encoding acts
# on dataframe columns before the model, left to the caller
PIPELINE_KEYS = ("clip_nonneg", "round_int", "sign_flip", "sort_quantiles")


def pipeline_options(tta: str | None, *options: bool | None) -> list[bool]:
    """`(clip_nonnegative, integer_round, sign_flip, sort_quantiles)`: each option given, else the preset's."""
    name = "none" if tta is None else str(tta).lower()
    if name not in PRESETS:
        raise ValueError(f"tta={tta!r}: expected one of {sorted(PRESETS)} or None")
    preset = PRESETS[name]
    return [bool(preset[k]) if o is None else bool(o) for k, o in zip(PIPELINE_KEYS, options)]


def read(get: Callable[[str, object], object]) -> dict:
    """Options from a config reader `get(key, default)`: `tta` = none | all | lite (preset, lite when absent), then
    `tta_<key>` = true / false override the preset one by one."""
    preset = str(get("tta", "lite") or "none").lower()
    if preset not in PRESETS:
        raise ValueError(f"tta should be none, all or lite, received {preset!r}")
    o = dict(PRESETS[preset])
    for k in KEYS:
        v = get(f"tta_{k}", None)
        if v is not None and str(v).lower() not in ("null", "none", ""):
            o[k] = str(v).lower() in ("1", "true", "yes", "on")
    return o


def target_encode(z_ctx, cats_ctx, cats_future=None, lam: float = 1.0):
    """Smoothed target encoding of one categorical covariate of one series.
    z_ctx (T,) target over the context (NaN allowed), cats_ctx (T,) its categories over the context, cats_future (H,)
    over the horizon (known covariate) or None. Returns (past (T,), future (H,) or None) as float32."""
    z = np.asarray(z_ctx, dtype=np.float64)
    ok = np.isfinite(z)
    mu = float(z[ok].mean()) if ok.any() else 0.0
    keys = np.asarray(cats_ctx).astype(str)
    uniq, inv = np.unique(keys, return_inverse=True)
    s = np.bincount(inv, weights=np.where(ok, z, 0.0), minlength=len(uniq))
    n = np.bincount(inv, weights=ok.astype(np.float64), minlength=len(uniq))
    enc = (lam * mu + s) / (lam + n)
    past = enc[inv].astype(np.float32)
    if cats_future is None:
        return past, None
    table = dict(zip(uniq.tolist(), enc.tolist()))
    fut = np.array([table.get(k, mu) for k in np.asarray(cats_future).astype(str)], dtype=np.float32)
    return past, fut


def target_mean(target_tv: np.ndarray) -> np.ndarray:
    """(T, V) target -> (T,) mean over the observed variates (NaN where none is observed)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.asarray(target_tv, dtype=np.float64), axis=1)
