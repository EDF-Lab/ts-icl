"""
Utility functions.
"""
import warnings

import yaml
import numpy as np
from omegaconf import DictConfig, OmegaConf

from bench import inference_options
from tsicl.pipeline import TSICL
from tsicl.utils import tta as tta_mod

def get_available_terms(dataset_name: str, config: dict) -> list[str]:
    """Get the terms that are actually defined in the config for a dataset."""
    datasets_config = config.get("datasets", {})
    if dataset_name not in datasets_config:
        return []
    dataset_config = datasets_config[dataset_name]
    available_terms = []
    for term in ["short", "medium", "long"]:
        if term in dataset_config and dataset_config[term].get("prediction_length") is not None:
            available_terms.append(term)
    return available_terms


def impute_nans_1d(series: np.ndarray) -> np.ndarray:
    series = series.astype(np.float32, copy=False)
    if not np.isnan(series).any():
        return series
    idx = np.arange(series.shape[0])
    mask = np.isfinite(series)
    if mask.sum() == 0:
        return np.nan_to_num(series, nan=0.0)
    series[~mask] = np.interp(idx[~mask], idx[mask], series[mask])
    return series


def clean_nan_target(series: np.ndarray) -> np.ndarray:
    if series.ndim == 1:
        return impute_nans_1d(series)
    if series.ndim == 2:
        cleaned = np.empty_like(series, dtype=np.float32)
        for i in range(series.shape[0]):
            cleaned[i] = impute_nans_1d(series[i])
        return cleaned
    return np.nan_to_num(series, nan=0.0)


def parse_dataset_key(dataset_key: str) -> tuple[str, str]:
    """
    Parse dataset key format '{dataset}/{freq}' in datasets.yaml

    Args:
        dataset_key: e.g., 'exchange_rate/D', 'ETTh1/H', 'bitbrains_rnd/5T'

    Returns:
        (dataset_name, freq): e.g., ('exchange_rate', 'D')
    """
    parts = dataset_key.split('/')
    if len(parts) != 2:
        raise ValueError(f"Invalid dataset key format: {dataset_key}. Expected 'dataset/freq'")
    return parts[0], parts[1]


def find_dataset_config(datasets_config: dict, dataset_key: str) -> tuple[str, str, dict]:
    """
    Find dataset configuration in datasets.yaml

    Args:
        datasets_config: 'datasets' dictionary in datasets.yaml
        dataset_key: dataset key, format as '{dataset_name}/{freq}' (e.g., 'IMOS/15T')

    Returns:
        (dataset_key, freq, config)
    """
    if dataset_key in datasets_config:
        name, freq = parse_dataset_key(dataset_key)
        return dataset_key, freq, datasets_config[dataset_key]

    # Compatible with old case of only passing dataset_name
    for key, config in datasets_config.items():
        name, freq = parse_dataset_key(key)
        if name == dataset_key:
            return key, freq, config

    raise ValueError(f"Dataset '{dataset_key}' not found in config")


def load_datasets_config(config_path: str) -> dict:
    """Load datasets.yaml configuration file"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_test_length(dataset_config: dict) -> int | None:
    """
    Get test_length value for a dataset

    Args:
        dataset_config: dataset specific configuration

    Returns:
        test_length value, if not configured, return None
    """
    if dataset_config and "test_length" in dataset_config:
        return dataset_config["test_length"]
    return None


# TS-ICL pipeline options of the TIME scripts, read from their hydra config (time.yaml): the model (inference
# preset and overrides, bench/inference_options.py), the context length and the test-time adaptation.


def load_model(cfg: DictConfig, model_path) -> TSICL:
    """The pipeline, with the inference preset and the options the config sets."""
    return TSICL(
        model_path          = model_path,
        allow_auto_download = False,
        detrend_threshold   = OmegaConf.select(cfg, "detrend_threshold", default="auto"),    # type: ignore
        constant_std_to_one = OmegaConf.select(cfg, "constant_std_to_one", default="auto"),  # type: ignore
        **inference_options.read(cfg),
    )


def context_length(cfg: DictConfig, model: TSICL, default="auto") -> int:
    """`context_length` of the config: `auto` (or null) = the longest the checkpoint supports, an int is capped at it."""
    n = OmegaConf.select(cfg, "context_length", default=default)
    if n is None or str(n).lower() == "auto":
        return int(model.max_context_length)
    if int(n) > model.max_context_length:
        warnings.warn(f"context_length={n} is longer than the checkpoint's maximum, capped at {model.max_context_length}")
    return min(int(n), int(model.max_context_length))


def tta_options(cfg: DictConfig, default: str) -> dict:
    """Keyword arguments of `TSICL.forecast` / `TSICL.impute`: `tta` (none | lite | all, `default` when absent), then
    `tta_<op>: true / false` override the preset one by one (src/tsicl/utils/tta.py)."""
    o = tta_mod.read(lambda k, d: OmegaConf.select(cfg, k, default=default if k == "tta" else d))
    return dict(clip_nonnegative=o["clip_nonneg"], integer_round=o["round_int"], sign_flip=o["sign_flip"],
                sort_quantiles=o["sort_quantiles"])
