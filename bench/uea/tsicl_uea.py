"""UEA multivariate classification benchmark of TS-ICL (`TSICL.classify`): the frozen imputer as a feature extractor +
kernel ridge.

For each dataset of config/datasets.yaml and each resample, the covariates of each channel are chosen on the train
series ("cov" mode: at most `max_cov`, the most correlated with it), then the classifiers of `variants` are fitted on
the train series and scored on the test series. The features of a series only depend on the series and on that
choice: they are extracted for all the series of the dataset and reused by every resample with the same choice (always
the case with at most max_cov + 1 channels, and in "ind" mode).

Many channels (DuckDuckGeese: 1345, PEMS-SF: 963): all the features would take tens of GB of host memory. Above
`stream_above_gb` (estimate), the kernels of the classifier are built channel by channel instead
(`tsicl.classification.block_kernels`: one channel's features in memory at a time), for each resample: no feature is
kept, so nothing is reused, but these datasets change their covariates at every resample anyway (more than max_cov + 1
channels). Same kernels, up to the order of the sums.

Resample 0 is the official split; resample i > 0 is the stratified resample of tsml-eval (`random_state=i`), as in the
TS-ICL v2 technical report (30 resamples). A (dataset, resample) whose `metrics.csv` exists is skipped (resumable).

    python bench/uea/tsicl_uea.py ++datasets=[BasicMotions,ERing] resamples=1

Data: UEA_REPO (.env), the aeon folder of the archive (`<Name>/<Name>_TRAIN.ts`); missing datasets are downloaded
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

from aeon.datasets import load_classification

from bench.ucr.tsicl_ucr import resample_indices
from bench.ucr.utils.read_results import make_table
from tsicl import TSICL
from tsicl.classification import TSICLClassifier, TSICLFeatureExtractor, block_kernels
from tsicl.classification.features import FeatureBlocks

# feature values per series and channel: G (4 x 512), P (32 x 512), A (26 x 512), LAST (512)
FEATURES_PER_CHANNEL = (4 + 32 + 26 + 1) * 512


def load_dataset(name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Official train / test split of a UEA dataset, as (n, C, T) float32 arrays and string labels."""
    Xtr, ytr = load_classification(name, split="train", extract_path=str(data_dir))
    Xte, yte = load_classification(name, split="test", extract_path=str(data_dir))
    if not (isinstance(Xtr, np.ndarray) and isinstance(Xte, np.ndarray)):
        raise ValueError(f"{name}: series of unequal lengths, not supported for multivariate classification")
    return Xtr.astype(np.float32), np.asarray(ytr), Xte.astype(np.float32), np.asarray(yte)


def memory_estimate_gb(n_series: int, n_channels: int) -> float:
    """Host memory of the features of all the series (float32) and of a classifier's standardized copy of the train
    features (float64): a rough estimate."""
    return n_series * n_channels * FEATURES_PER_CHANNEL * (4 + 8) / 1e9


def run_dataset(
    name: str,
    model: TSICL,
    data_dir: Path,
    output_dir: Path,
    variants: list[str],
    resamples: int,
    multivariate: str,
    max_cov: int,
    max_len: int | None,
    random_state: int,
    max_memory_gb: float | None,
    overwrite: bool,
    stream_above_gb: float | None = None,
) -> None:
    """Every resample not done yet (one `metrics.csv` per resample), features reused across resamples when the choice
    of covariates does not change."""

    todo = [r for r in range(resamples) if overwrite or not (output_dir / f"resample_{r}" / "metrics.csv").exists()]
    if not todo:
        print("    done in a previous run, skipped (++overwrite=true to recompute)")
        return

    Xtr, ytr, Xte, yte = load_dataset(name, data_dir)
    X, y = np.concatenate([Xtr, Xte]), np.concatenate([ytr, yte])
    n_channels = X.shape[1]
    memory = memory_estimate_gb(len(X), n_channels)
    print(f"    {len(ytr)} train / {len(yte)} test series, {n_channels} channels, length {X.shape[2]}, "
          f"{len(np.unique(y))} classes; features about {memory:.1f} GB")
    stream = stream_above_gb is not None and memory > stream_above_gb
    if stream:
        print(f"    above stream_above_gb={stream_above_gb}: kernels built channel by channel, no features kept")
    elif max_memory_gb is not None and memory > max_memory_gb:
        print(f"    skipped: above max_memory_gb={max_memory_gb}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cached_key: tuple | None = None
    cached_features: FeatureBlocks | None = None

    for r in todo:
        itr, ite = resample_indices(ytr, yte, r)
        t0 = time()

        # the covariates of each channel are chosen on the train series of this resample
        extractor = TSICLFeatureExtractor(model, device=device, mode=multivariate, max_cov=max_cov, max_len=max_len)
        extractor.fit(X[itr])
        if stream:
            t1 = time()
            kernels = block_kernels(extractor, X, itr, ite)
            print(f"    kernels of {len(X)} series ({n_channels} channels) in {time() - t1:.1f}s")
            row = {"resample": r, "n_train": len(itr), "n_test": len(ite), "features_reused": False}
            for v in variants:
                clf = TSICLClassifier(v, extractor=extractor, random_state=random_state)
                clf.fit(X[itr], y[itr], kernels=kernels)
                row[v] = clf.score(X[ite], y[ite], kernels=kernels)
                if v == "auto":
                    row["auto_pick"] = clf.pick_
            row["Time (s)"] = time() - t0
            _write(output_dir, r, row, variants, reused=False)
            continue
        key = None if extractor.cov_channels_ is None else tuple(map(tuple, extractor.cov_channels_))
        reused = cached_features is not None and key == cached_key
        if not reused:
            cached_features = None                   # one set of features in memory at a time
            t1 = time()
            cached_key, cached_features = key, extractor.transform(X)
            print(f"    features of {len(X)} series in {time() - t1:.1f}s")
        features = cached_features

        row = {"resample": r, "n_train": len(itr), "n_test": len(ite), "features_reused": reused}
        for v in variants:
            clf = TSICLClassifier(v, extractor=extractor, random_state=random_state)
            clf.fit(X[itr], y[itr], features=features[itr])
            row[v] = clf.score(X[ite], y[ite], features=features[ite])
            if v == "auto":
                row["auto_pick"] = clf.pick_
        row["Time (s)"] = time() - t0             # includes the feature extraction when it ran for this resample
        _write(output_dir, r, row, variants, reused)


def _write(output_dir: Path, r: int, row: dict, variants: list[str], reused: bool) -> None:
    out = output_dir / f"resample_{r}"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "metrics.csv.tmp"
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, out / "metrics.csv")          # written at once: marks the resample as done
    print(f"    resample {r}: " + "  ".join(f"{v} {row[v]:.3f}" for v in variants)
          + ("  (features reused)" if reused else ""))


@hydra.main(version_base=None, config_path="config", config_name="uea")
def main(cfg: DictConfig):

    load_dotenv()
    this_dir = Path(__file__).resolve().parent

    data_dir = Path(os.environ.get("UEA_REPO", this_dir / "data"))
    data_dir.mkdir(parents=True, exist_ok=True)

    if cfg.get("datasets"):
        names = list(cfg.datasets)
    else:
        with open(this_dir / "config" / "datasets.yaml") as file:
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
    model = TSICL(model_path=model_path, allow_auto_download=False)

    expe_path = this_dir / "results" / str(cfg.results_name)

    for name in names:
        print(f"\nDataset: {name}")
        run_dataset(
            name          = name,
            model         = model,
            data_dir      = data_dir,
            output_dir    = expe_path / name,
            variants      = variants,
            resamples     = int(cfg.resamples),
            multivariate  = str(cfg.multivariate),
            max_cov       = int(cfg.max_cov),
            max_len       = cfg.get("max_len", None),
            random_state  = int(cfg.random_state),
            max_memory_gb = cfg.get("max_memory_gb", None),
            overwrite     = bool(cfg.get("overwrite", False)),
            stream_above_gb = cfg.get("stream_above_gb", None),
        )
        if expe_path.exists():
            make_table(expe_path, variants).to_csv(expe_path / f"uea_{cfg.results_name}.csv")

    if expe_path.exists():
        print(f"\n{make_table(expe_path, variants).round(3).to_string()}")
    print(f"\n{'=' * 60}\nAll experiments completed! Results saved to: {expe_path}\n{'=' * 60}")


if __name__ == "__main__":
    main()
