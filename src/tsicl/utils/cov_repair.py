"""Inference-time repair of partially missing covariates (`TSICL(cov_repair=True)`).

The model is not robust to covariates missing on part of the context 

Rule, on the window the model sees (last `context_length` steps), per covariate:
  1. never observed in the window, or observed on fewer than `min_span` final steps: dropped;
  2. otherwise the context starts where every kept covariate is observed (target cut too);
  3. inner gaps (and trailing ones, horizon included for known covariates) linearly interpolated,
     the ends taking the nearest observation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _like(x: np.ndarray, ref):
    """`x` back to the type (tensor or array) and dtype of `ref`."""
    if isinstance(ref, torch.Tensor):
        return torch.as_tensor(x, dtype=ref.dtype)
    return x.astype(np.asarray(ref).dtype, copy=False)


def _first_observed(x: np.ndarray) -> int:
    """Step from which every column has started (its first observation), len(x) if a column is
    never observed."""
    ok = np.isfinite(x.reshape(len(x), -1))
    if not ok.any(0).all():
        return len(x)
    return int(ok.argmax(0).max())


def _interp(x: np.ndarray) -> np.ndarray:
    """Per column: NaN linearly interpolated, ends = nearest observation."""
    x = x.astype(np.float64, copy=True)
    flat = x.reshape(len(x), -1)
    i = np.arange(len(x))
    for c in range(flat.shape[1]):
        ok = np.isfinite(flat[:, c])
        if ok.any() and not ok.all():
            flat[~ok, c] = np.interp(i[~ok], i[ok], flat[ok, c])
    return flat.reshape(x.shape)


def repair_covariates(item: dict[str, Any], context_length: int, min_span: int) -> dict[str, Any]:
    """One input dict (`target`, `past_covariates`, `future_covariates`), repaired as described above."""
    past = item.get("past_covariates") or {}
    if not past:
        return item
    fut = item.get("future_covariates") or {}
    y = item["target"]
    T = len(y)
    L = min(T, int(context_length))
    s0 = T - L

    keep, start = [], 0
    for k, v in past.items():
        v = _np(v)
        first = _first_observed(v[s0:T])
        if L - first < min_span:
            continue
        keep.append(k)
        start = max(start, first)
    cut = s0 + start if start > 0 else 0

    out = {k: v for k, v in item.items() if k not in ("past_covariates", "future_covariates")}
    out["target"] = y[cut:] if cut else y
    if keep:
        pc, fc = {}, {}
        for k in keep:
            p = _np(past[k])[cut:]
            if k in fut:
                f = _np(fut[k])
                both = _interp(np.concatenate([p, f], axis=0))
                pc[k], fc[k] = _like(both[:len(p)], past[k]), _like(both[len(p):], fut[k])
            else:
                pc[k] = _like(_interp(p), past[k])
        out["past_covariates"] = pc
        if fc:
            out["future_covariates"] = fc
    return out
