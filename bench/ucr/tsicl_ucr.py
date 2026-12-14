"""UCR classification benchmark of TS-ICL (`TSICL.classify`): the frozen imputer as a feature extractor + kernel ridge.

For each dataset of config/<datasets_file> (datasets.yaml: the 112 equal-length datasets; datasets_128.yaml: all 128,
unequal lengths and missing values included), each resample is one call of `TSICL.classify` (all the `variants` at
once, fitted on its train series and scored on its test series): the features of a series are extracted at the first
resample and read from the pipeline's feature cache afterwards (univariate features depend on the series only).

Resample 0 is the official split; resample i > 0 is the stratified resample of tsml-eval (`random_state=i`), as in the
TS-ICL v2 technical report (30 resamples). A (dataset, resample) whose `metrics.csv` exists is skipped (resumable).

    python bench/ucr/tsicl_ucr.py ++datasets=[Coffee,ECG200] resamples=1

Data: UCR_REPO (.env), the aeon folder of the archive (`<Name>/<Name>_TRAIN.ts`); missing datasets are downloaded
there (`prefetch_only=true` downloads all of them, without running the model).
"""
import os
import sys
from pathlib import Path
from time import time

import hydra
import numpy as np
import pandas as pd
import torch
import yaml
from dotenv import load_dotenv
from omegaconf import DictConfig

sys.path.insert(0, os.getcwd())

from aeon.benchmarking.resampling import stratified_resample_data
from aeon.datasets import load_classification

from bench import inference_options
from bench.ucr.utils.read_results import make_table
from tsicl import TSICL


def _univariate(X) -> np.ndarray:
    """aeon's (n, 1, T) array -> (n, T) float32; its list of (1, T_i) arrays (unequal lengths) -> an object array of
    1-D float32 series (indexable like the array, read by TSICL.classify as a ragged collection). NaN kept."""
    if isinstance(X, np.ndarray) and X.dtype != object:
        return X[:, 0].astype(np.float32)
    out = np.empty(len(X), dtype=object)
    out[:] = [np.asarray(x, dtype=np.float32).reshape(-1) for x in X]
    return out


def load_dataset(name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Official train / test split of a UCR dataset: series as `_univariate` gives them, and string labels."""
    Xtr, ytr = load_classification(name, split="train", extract_path=str(data_dir)) # type: ignore
    Xte, yte = load_classification(name, split="test", extract_path=str(data_dir))  # type: ignore
    return _univariate(Xtr), np.asarray(ytr), _univariate(Xte), np.asarray(yte)


def describe(X: np.ndarray) -> str:
    """Length (or length range) of the series, and the share of missing steps if any."""
    lengths = [len(x) for x in X] if X.dtype == object else [X.shape[1]]
    s = f"length {min(lengths)}" if min(lengths) == max(lengths) else f"lengths {min(lengths)}-{max(lengths)}"
    nan = sum(int(np.isnan(x).sum()) for x in X) / sum(len(x) for x in X)
    return s + (f", {100 * nan:.1f}% missing" if nan > 0 else "")


def resample_indices(ytr: np.ndarray, yte: np.ndarray, resample: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into train + test) of the train and test series of a resample, as tsml-eval: resample 0 is the
    official split, resample i the stratified resample with random_state=i."""
    n_tr, n_te = len(ytr), len(yte)
    if resample == 0:
        return np.arange(n_tr), n_tr + np.arange(n_te)
    # stratified_resample_data only shuffles rows: resample the row indices instead of the series
    itr, _, ite, _ = stratified_resample_data(
        np.arange(n_tr)[:, None], ytr, n_tr + np.arange(n_te)[:, None], yte, random_state=resample
    )
    return np.asarray(itr)[:, 0], np.asarray(ite)[:, 0]


def run_dataset(
    name: str,
    model: TSICL,
    data_dir: Path,
    output_dir: Path,
    variants: list[str],
    resamples: int,
    max_len: int | None,
    random_state: int,
    overwrite: bool,
    cache_gb: float | None = 4.0,
) -> None:
    """Every resample not done yet (one `metrics.csv` per resample), each one call of `TSICL.classify`: the features of
    a series are extracted at its first resample and taken from the pipeline's cache afterwards."""

    todo = [r for r in range(resamples) if overwrite or not (output_dir / f"resample_{r}" / "metrics.csv").exists()]
    if not todo:
        print("    done in a previous run, skipped (++overwrite=true to recompute)")
        return

    Xtr, ytr, Xte, yte = load_dataset(name, data_dir)
    X, y = np.concatenate([Xtr, Xte]), np.concatenate([ytr, yte])
    print(f"    {len(ytr)} train / {len(yte)} test series, {describe(X)}, {len(np.unique(y))} classes")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for r in todo:
        itr, ite = resample_indices(ytr, yte, r)
        t0 = time()
        results = model.classify(
            X[itr], y[itr], X[ite],
            variant      = variants,
            max_len      = max_len,
            return_info  = True,
            device       = device,
            random_state = random_state,
            cache_gb     = cache_gb,
        )
        row = {"resample": r, "n_train": len(itr), "n_test": len(ite)}
        for v, (labels, info) in results.items(): # type: ignore
            row[v] = float((labels == y[ite]).mean()) # type: ignore
            if v == "auto":
                row["auto_pick"] = info["pick"]
        row["features_cached"] = info["cached"]   # share of the series whose features came from the cache
        # wall time of the call: the feature extraction falls on the first resample, the next ones read the cache
        row["Time (s)"] = time() - t0  # type: ignore

        out = output_dir / f"resample_{r}"
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / "metrics.csv.tmp"
        pd.DataFrame([row]).to_csv(tmp, index=False)
        os.replace(tmp, out / "metrics.csv")      # written at once: marks the resample as done
        print(f"    resample {r}: " + "  ".join(f"{v} {row[v]:.3f}" for v in variants)
              + f"  ({row['Time (s)']:.1f}s, features {100 * info['cached']:.0f}% cached)")
    model.clear_feature_cache()                   # one dataset in the cache at a time


@hydra.main(version_base=None, config_path="config", config_name="ucr")
def main(cfg: DictConfig):

    load_dotenv()
    this_dir = Path(__file__).resolve().parent

    data_dir = Path(os.environ.get("UCR_REPO", this_dir / "data"))
    data_dir.mkdir(parents=True, exist_ok=True)

    if cfg.get("datasets"):
        names = list(cfg.datasets)
    else:
        with open(this_dir / "config" / str(cfg.get("datasets_file") or "datasets.yaml")) as file:
            names = yaml.safe_load(file)["datasets"]
        names = names[: cfg.num_datasets] if cfg.get("num_datasets") is not None else names

    if cfg.get("prefetch_only", False):
        for name in names:
            load_dataset(name, data_dir)
            print(f"[prefetch] {name}")
        print(f"{len(names)} datasets in {data_dir}")
        return

    variants = list(cfg.variants)
    model_path = Path(os.environ.get("TSICL_PATH", "not_found"))
    assert model_path.exists(), f"TSICL_PATH={model_path} not found: set it in the .env at the root of the repo"
    
    model = TSICL(model_path=model_path, allow_auto_download=False, **inference_options.read(cfg))
    print("Inference options: " + ", ".join(f"{k}={v}" for k, v in model.inference_options.items()))

    expe_path = this_dir / "results" / str(cfg.results_name)

    for name in names:
        print(f"\nDataset: {name}")
        run_dataset(
            name         = name,
            model        = model,
            data_dir     = data_dir,
            output_dir   = expe_path / name,
            variants     = variants,
            resamples    = int(cfg.resamples),
            max_len      = cfg.get("max_len", None),
            random_state = int(cfg.random_state),
            overwrite    = bool(cfg.get("overwrite", False)),
            cache_gb     = cfg.get("cache_gb", 4.0),
        )
        table = make_table(expe_path, variants)
        table.to_csv(expe_path / f"ucr_{cfg.results_name}.csv")

    print(f"\n{make_table(expe_path, variants).round(3).to_string()}")
    print(f"\n{'=' * 60}\nAll experiments completed! Results saved to: {expe_path}\n{'=' * 60}")


if __name__ == "__main__":
    main()
