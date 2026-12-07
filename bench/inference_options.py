"""Inference options of the benchmarks, read from a hydra config, and the size of the chunks a runner hands to the
pipeline. The presets, their defaults and the adaptation to the machine are the pipeline's
(`TSICL(inference=..., **options)`, src/tsicl/utils/inference.py).
"""
from __future__ import annotations

from omegaconf import OmegaConf

# option of the pipeline -> its config key (the others have the same name)
KEYS = dict(precision="inference_precision", compile="compile", token_budget="token_budget",
            group_ragged="group_ragged", nan_fill="nan_fill", cov_repair="cov_repair")
_MISSING = object()


def read(cfg) -> dict:
    """Keyword arguments of `TSICL` from a hydra config: `inference` (preset, fast when absent) and the options the
    config sets. An option absent from the config is left to the preset; `token_budget: null` means no budget."""
    kwargs: dict = {"inference": str(OmegaConf.select(cfg, "inference", default="fast") or "fast").lower()}
    for k, ck in KEYS.items():
        v = OmegaConf.select(cfg, ck, default=_MISSING)
        if v is _MISSING or (v is None and k != "token_budget"):
            continue
        if k == "token_budget":
            v = None if v is None else "auto" if str(v).lower() == "auto" else int(v)
        elif k in ("precision", "nan_fill"):
            v = str(v)
        else:
            v = bool(v)
        kwargs[k] = v
    return kwargs


def chunk(o: dict, batch_size: int) -> int:
    """Series handed to the pipeline per call (`o`: `TSICL.inference_options`): everything when it sizes and groups
    the batches itself, else `batch_size`."""
    return 1 << 16 if (o["token_budget"] is not None or o["group_ragged"]) else batch_size
