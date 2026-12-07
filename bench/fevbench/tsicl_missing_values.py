from __future__ import annotations

from typing import cast
import os
import sys
from pathlib import Path
from time import time
from unittest.mock import patch

import hydra
from omegaconf import DictConfig, OmegaConf
from dotenv import load_dotenv

import random
import numpy as np
import pandas as pd
from scipy.stats import gmean

import datasets
import fev

import torch
from einops import rearrange

# root of the repo, for `bench` (whatever the working directory):
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench import inference_options
from bench.fevbench.utils import report
from bench.fevbench.utils.missing_values import apply_pointwise_mask, derive_series_rng
from tsicl.pipeline import TSICL

DEFAULT_MASKING_RATIOS = [0.3, 0.5, 0.7, 0.9, 0]


# ---------------------------------------------------------------------------
# fev-bench data helpers borrowed from Chronos2 pipeline
# ---------------------------------------------------------------------------


def _cast_fev_features(
    past_data: "datasets.Dataset",
    future_data: "datasets.Dataset",
    target_columns: list[str],
    past_dynamic_columns: list[str],
    known_dynamic_columns: list[str],
) -> tuple["datasets.Dataset", "datasets.Dataset"]:
    import datasets

    dynamic_columns = [*past_dynamic_columns, *known_dynamic_columns]
    cat_cols = []
    for col in dynamic_columns:
        item = past_data[0][col]
        if not np.issubdtype(item.dtype, np.number):
            cat_cols.append(col)

    numeric_cols = target_columns + list(set(dynamic_columns) - set(cat_cols))
    past_feature_updates = {col: datasets.Sequence(datasets.Value("float64")) for col in numeric_cols} | {
        col: datasets.Sequence(datasets.Value("string")) for col in cat_cols
    }
    past_data_features = past_data.features
    past_data_features.update(past_feature_updates)
    past_data = past_data.cast(past_data_features)

    future_cat_cols = [k for k in cat_cols if k in known_dynamic_columns]
    future_numeric_cols = list(set(known_dynamic_columns) - set(future_cat_cols))
    future_feature_updates = {col: datasets.Sequence(datasets.Value("float64")) for col in future_numeric_cols} | {
        col: datasets.Sequence(datasets.Value("string")) for col in future_cat_cols
    }
    future_data_features = future_data.features
    future_data_features.update(future_feature_updates)
    future_data = future_data.cast(future_data_features)

    return past_data, future_data


def convert_fev_window_to_list_of_dicts_input(
    window: "fev.EvaluationWindow",
    as_univariate: bool,
    masking_ratio: float,
    max_context_len: int,
    base_seed: int,
    task_idx: int,
    window_idx: int,
) -> tuple[list[dict[str, torch.Tensor | dict[str, torch.Tensor]]], list[str], list[str], list[str]]:
    """
    (i) Prepare fev inputs (ii) cut to max_context_len (iii) apply pointwise mask (to target only)
    """
    import fev

    if as_univariate:
        past_data, future_data = fev.convert_input_data(window, adapter="datasets", as_univariate=True)
        target_columns = ["target"]
        past_dynamic_columns = []
        known_dynamic_columns = []
    else:
        past_data, future_data = window.get_input_data()
        target_columns = window.target_columns
        past_dynamic_columns = window.past_dynamic_columns
        known_dynamic_columns = window.known_dynamic_columns

    past_data, future_data = _cast_fev_features(
        past_data=past_data,
        future_data=future_data,
        target_columns=target_columns,
        past_dynamic_columns=past_dynamic_columns,
        known_dynamic_columns=known_dynamic_columns,
    )

    num_series: int = len(past_data)
    num_past_covariates: int = len(past_dynamic_columns)
    num_future_covariates: int = len(known_dynamic_columns)

    # We use numpy format because torch does not support str covariates
    target_data = past_data.select_columns(target_columns).with_format("numpy")
    # past of past-only and known-future covariates
    dynamic_columns = [*past_dynamic_columns, *known_dynamic_columns]
    past_covariate_data = past_data.select_columns(dynamic_columns).with_format("numpy")
    future_known_data = future_data.select_columns(known_dynamic_columns).with_format("numpy")

    if num_past_covariates + num_future_covariates > 0:
        assert len(past_covariate_data) == num_series
    if num_future_covariates > 0:
        assert len(future_known_data) == num_series

    inputs: list[dict[str, torch.Tensor | dict[str, torch.Tensor]]] = []
    for idx, target_row in enumerate(target_data):
        target_row = cast(dict, target_row)
        # this assumes that the targets have the same length for multivariate tasks
        target_tensor_i = np.stack([target_row[col] for col in target_columns])
        target_tensor_i = target_tensor_i[:,-max_context_len:]
        if masking_ratio > 0.0:
            rng = derive_series_rng(base_seed, task_idx, window_idx, idx)
            list_masked_tensor = [
                torch.Tensor(
                    apply_pointwise_mask(
                        target_tensor_i[channel_idx], masking_ratio, rng
                    )    
                )
                for channel_idx in range(len(target_tensor_i))
            ]
            target_tensor_i = torch.stack(list_masked_tensor, dim=1)
            entry: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
                "target": target_tensor_i
            }
        else:
            entry: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
                "target": torch.Tensor(rearrange(target_tensor_i,"c t -> t c"))
            }

        if len(dynamic_columns) > 0:
            past_covariate_row = past_covariate_data[idx]
            entry["past_covariates"] = {
                col: torch.Tensor(rearrange(past_covariate_row[col], "t -> t 1")) for col in dynamic_columns if past_covariate_row[col].dtype.kind in "fuib"
            }

        if len(known_dynamic_columns) > 0:
            future_known_row = future_known_data[idx]
            entry["future_covariates"] = {
                col: torch.Tensor(rearrange(future_known_row[col], "t -> t 1")) for col in known_dynamic_columns if future_known_row[col].dtype.kind in "fuib"
            }

        inputs.append(entry)

    return inputs, target_columns, past_dynamic_columns, known_dynamic_columns


# ---------------------------------------------------------------------------
# Local-only data loading helpers
# ---------------------------------------------------------------------------


def _force_offline_mode() -> None:
    """Prevent any Hugging Face network call when loading FEV datasets."""
    for var in ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(var, "1")


def _install_list_feature_compat() -> None:
    """Map the `List` feature type (datasets>=3.0) to `Sequence`.

    The FEV snapshots on disk were saved by a newer `datasets` that emits
    `{"_type": "List", ...}` for list columns. Older `datasets` versions
    (which the cluster env pins) raise `Feature type 'List' not found`.
    Aliasing `List` -> `Sequence` fixes decoding and keeps fev's
    `isinstance(feat, datasets.Sequence)` checks intact.
    """
    from datasets.features import features as _ff

    if "List" not in _ff._FEATURE_TYPES:
        _ff._FEATURE_TYPES["List"] = _ff.Sequence # type: ignore


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batchify(lst: list, batch_size: int):
    """Convert list into batches of desired size."""
    for i in range(0, len(lst), batch_size):
        yield lst[i : i + batch_size]

# ---------------------------------------------------------------------------
# TS-ICL utils to run fev-bench
# ---------------------------------------------------------------------------


def _predict_window_missing(
    model: TSICL,
    inputs: list,
    horizon: int,
    quantile_levels: list[float],
    max_context_length: int,
    batch_size: int = 64,
    device_map: str = "cuda",
    stats: dict | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (quantiles[N, T, Q], means[N, T]) for a single FEV window. `stats["unobserved"]` counts the series
    with no observed value after masking (forecast 0)."""
    
    # alloc some space:
    list_quantiles, list_means = [],[]

    # the pipeline sizes and groups the batches itself under a token budget: hand it the whole window then
    chunk = inference_options.chunk(model.inference_options, batch_size)
    for batch in batchify(inputs, batch_size=chunk):

        # series left with no observed value after masking get a zero forecast
        observed = np.array([bool((~torch.as_tensor(x["target"]).isnan()).any()) for x in batch])
        if stats is not None:
            stats["unobserved"] = stats.get("unobserved", 0) + int((~observed).sum())
        c = torch.as_tensor(batch[0]["target"]).shape[-1]
        batch_q = torch.full((len(batch), c, horizon, len(quantile_levels)), float("nan"))
        if observed.any():
            with torch.no_grad():
                _, q_obs = model.forecast(
                        inputs            = [x for x, o in zip(batch, observed) if o],
                        prediction_length = horizon,
                        batch_size        = batch_size,
                        quantile_levels   = quantile_levels,
                        context_length    = max_context_length,
                        device            = torch.device(device_map),
                        denormalize       = True,
                        squeeze_output    = False
                )
            # since fev tasks are homogenous, we can safely stack the list of tensors into a single tensor
            if isinstance(q_obs, list):
                q_obs = torch.stack(q_obs, dim=0) # (b c t q)
            batch_q[torch.from_numpy(observed)] = q_obs.float().cpu()
        batch_q = torch.nan_to_num(batch_q, nan=0.0)

        quantiles_np = batch_q.numpy()                 # (bs, num_variates, horizon, num_quantiles)
        mean_np = quantiles_np.mean(axis=-1)           # (bs, num_variates, horizon)

        # append all forecasts:
        list_quantiles.append(quantiles_np)
        list_means.append(mean_np)

    # stack:
    quantiles_np = np.concatenate(list_quantiles, axis=0)
    mean_np      = np.concatenate(list_means, axis=0)

    return quantiles_np, mean_np


def run_tsicl_experiment_missing(
    task,
    model: TSICL,
    masking_ratio: float,
    task_idx: int,
    base_seed: int,
    output_dir: str | Path | None = None,
    as_univariate: bool = True,
    batch_size: int = 32,
    max_context_length: int = 2048,
    use_covariates: bool = False,
    use_static_covariates: bool = False,
    quantile_levels: list[float] | None = None,
) -> tuple[list[datasets.DatasetDict], float, dict]:
    """ Run TS-ICL experiments."""

    # Set CUDA device
    device_map = "cuda" if torch.cuda.is_available() else "cpu"
    
    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    assert output_dir is not None
    Path(output_dir).mkdir(exist_ok=True)
    
    inference_time = 0.0
    predictions_per_window = []
    nb_samples = 0

    # loop through all windows:
    stats: dict = {}     # for the console report only (report.py)
    for window_idx, window in enumerate(task.iter_windows()):
        
        # prepare data (chronos2 utils):
        inputs, target_columns, past_dynamic_columns, known_dynamic_columns = (
            convert_fev_window_to_list_of_dicts_input(
                window          = window,
                as_univariate   = as_univariate,
                masking_ratio   = masking_ratio,
                max_context_len = max_context_length,
                base_seed       = base_seed,
                task_idx        = task_idx,
                window_idx      = window_idx
            )
        )
        
        stats.setdefault("series_per_window", len(inputs))

        num_variates: int = len(target_columns) + len(past_dynamic_columns) + len(known_dynamic_columns)
        if batch_size < num_variates:
            batch_size = num_variates

        t0 = time()
        # run forward pass on every input in the window:
        quantiles_np, means_np = _predict_window_missing(
            model                 = model,
            inputs                = inputs,
            horizon               = task.horizon,
            quantile_levels       = quantile_levels,
            max_context_length    = max_context_length,
            batch_size            = batch_size,
            device_map            = device_map,
            stats                 = stats
        )
        inference_time += time() - t0
        nb_samples += len(quantiles_np)

        # store forecast in the right format (from chronos2 pipeline):
        multivariate_forecast: dict[str, dict[str, np.ndarray]] = {
            variate_name: {} for variate_name in target_columns
        }
        point_forecast = means_np  # [num_items, n_variates, horizon]

        for v_idx, variate_name in enumerate(target_columns):
            multivariate_forecast[variate_name]["predictions"] = point_forecast[:, v_idx]

        for q_idx, level in enumerate(quantile_levels):
            for v_idx, variate_name in enumerate(target_columns):
                multivariate_forecast[variate_name][str(level)] = quantiles_np[:, v_idx, :, q_idx]

        predictions_dict: dict = {}
        for variate_name in target_columns:
            predictions_dict[variate_name] = datasets.Dataset.from_dict(
                {
                    k: multivariate_forecast[variate_name][k]
                    for k in ["predictions"] + [str(q) for q in quantile_levels]
                }
            )
        predictions = datasets.DatasetDict(predictions_dict)
        predictions.set_format("numpy")

        if as_univariate:
            predictions = fev.utils.combine_univariate_predictions_to_multivariate(
                predictions, window.target_columns
            )
        
        predictions_per_window.append(predictions)

    extra_info = {
        "model_config": {
            "model_name"            : "TS-ICL",
            "context_length"        : max_context_length,
            "quantile_levels"       : quantile_levels,
            "use_covariates"        : use_covariates,
            "use_static_covariates" : use_static_covariates,
            "masking_ratio"         : masking_ratio,
            "inference"             : dict(model.inference_options),
        },
        "nb_samples" : nb_samples,
        report.REPORT_KEY : {
            "series_per_window" : stats.get("series_per_window"),
            "covariates"        : None,
            "notes"             : [f"{stats['unobserved']} series with no observed value after masking, forecast 0"]
                                  if stats.get("unobserved") else [],
        },
    }
    return predictions_per_window, inference_time, extra_info


@hydra.main(version_base=None, config_path="config", config_name="fevbench")
def main(cfg : DictConfig):

    load_dotenv()

    _force_offline_mode()
    _install_list_feature_compat()
    datasets.disable_progress_bars()
    _set_seed(int(cfg.seed))

    # 
    this_file_dir = os.path.dirname(__file__)

    # data storage path:
    fev_repo = Path( os.environ.get("FEV_BENCH_REPO", "not_found") )
    assert fev_repo.exists()

    # get model ckpt path:
    model_path = Path( os.environ.get("TSICL_PATH", "not_found") )
    assert model_path.exists()

    base_seed = int(cfg.seed)

    # build output path:
    output_path = Path( this_file_dir ) / "results" / "with_missing_values"
    output_path.mkdir(exist_ok=True, parents=True)

    # get yaml:
    config_path = Path( this_file_dir ) / "config" / "tasks.yaml"
    assert config_path.exists()

    # get masking ratios:
    # model, built once for every task and ratio (bench/inference_options.py: preset and option overrides):
    print("Loading the model...", flush=True)
    model = TSICL(
        model_path          = model_path,
        allow_auto_download = False,
        detrend_threshold   = OmegaConf.select(cfg, "detrend_threshold", default="auto"),     # type: ignore
        constant_std_to_one = OmegaConf.select(cfg, "constant_std_to_one", default="auto"),   # type: ignore
        **inference_options.read(cfg),
    )

    # context length: `auto` = the longest the checkpoint supports, an int is capped at it:
    context_length = OmegaConf.select(cfg, "context_length", default="auto")
    if context_length is None or str(context_length).lower() == "auto":
        context_length = model.max_context_length
    context_length = min(int(context_length), model.max_context_length)

    masking_ratios = list(
        OmegaConf.select(cfg, "masking_ratios", default=DEFAULT_MASKING_RATIOS)
    )

    # instantiate benchmark:
    benchmark = fev.Benchmark.from_yaml(str(config_path))

    num_tasks = OmegaConf.select(cfg, "num_tasks", default=None)
    requested_tasks = (
        benchmark.tasks if num_tasks is None else benchmark.tasks[: int(num_tasks)]
    )

    # get list of tasks:
    # (position in the benchmark, task): the masks are seeded by the position, so a task missing locally does not
    # change the masks of the others
    tasks: list[tuple[int, fev.Task]] = []
    missing: list[str] = []      # no local snapshot in FEV_BENCH_REPO
    for position, task in enumerate(requested_tasks, 1):
        task.dataset_path = str(fev_repo)
        try:
            task.load_full_dataset()
            tasks.append((position, task))
        except Exception:
            missing.append(str(task.dataset_config))

    # set expe parameters:
    use_covariates     = bool(OmegaConf.select(cfg, "use_covariates", default=False))
    use_static_covariates = bool(
        OmegaConf.select(cfg, "use_static_covariates", default=False)
    )

    auto_context = str(OmegaConf.select(cfg, "context_length", default="auto")).lower() in ("auto", "none")
    tasks_line = f"{len(tasks)} / {len(benchmark.tasks)}"
    if missing:
        tasks_line += f" · missing locally: {report.names(missing)}"
    report.header(f"TS-ICL on fev-bench with missing values · {model_path.name}", [
        ("missing",    ", ".join(f"{int(round(float(r) * 100))}%" for r in masking_ratios)
                       + f" of the context, pointwise (seed {base_seed})"),
        ("context",    f"{context_length}{' (auto)' if auto_context else ''} · detrend {model.detrend_threshold}"
                       f" · constant std → 1 {model.constant_std_to_one}"),
        ("inference",  report.inference_line(model.inference, dict(model.inference_options))),
        ("tta",        "lite: sort_quantiles, clip_nonneg, round_int (TSICL.forecast default)"),
        ("covariates", "off (to_univariate: each target variate alone)"),
        ("tasks",      tasks_line),
        ("results",    str(output_path.relative_to(Path.cwd()) if output_path.is_relative_to(Path.cwd())
                           else output_path)),
    ])

    labels = [str(t.dataset_config or t.task_name or f"task_{i}") for i, t in tasks]
    per_ratio: list[tuple[int, report.TaskReport]] = []

    for ratio in masking_ratios:
        ratio = float(ratio)
        ratio_pct = int(round(ratio * 100))

        out_csv = output_path / "fevbench_tsicl_missing_{}.csv".format(ratio_pct)

        summaries = []

        # one line per task (report.py)
        print(f"── {ratio_pct}% missing " + "─" * 40, flush=True)
        progress = report.TaskReport(labels)
        per_ratio.append((ratio_pct, progress))
        for run_idx, ((task_idx, task), task_label) in enumerate(zip(tasks, labels), 1):

            try:
                predictions_per_window, inference_time, extra_info = run_tsicl_experiment_missing(
                    task                  = task,
                    model                 = model,
                    output_dir            = output_path,
                    masking_ratio         = ratio,
                    task_idx              = task_idx,
                    base_seed             = base_seed,
                    as_univariate         = True,
                    batch_size            = getattr(cfg, "batch_size", 64),
                    max_context_length    = context_length,
                    use_covariates        = use_covariates,
                    use_static_covariates = use_static_covariates,
                    quantile_levels       = list(
                        getattr(cfg, "quantiles", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
                    ),
                )

            except Exception as e:
                import traceback
                traceback.print_exc()
                progress.fail(run_idx, task_label, e)
                continue

            stats = report.pop_stats(extra_info)

            evaluation_summary = task.evaluation_summary(
                predictions_per_window,
                model_name       = "TS-ICL",
                inference_time_s = inference_time,
                extra_info       = extra_info,
            )
            evaluation_summary["nb_chunks"] = extra_info["nb_samples"]
            summaries.append(evaluation_summary)
        
            # Show and save the results
            summary_df = pd.DataFrame(summaries)
            summary_df.to_csv(output_path / f"all_metrics_{ratio_pct}.csv", index=False)

            metrics = summary_df[[
                "dataset_config",
                "horizon",
                "nb_chunks",
                "num_windows",
                "task_name",
                "SQL",
                "MASE",
                "WAPE",
                "WQL",
                "inference_time_s"
            ]]
            progress.task(run_idx, task_label, evaluation_summary, stats, inference_time)

            metrics = metrics.sort_values(
                by=["task_name"],
                ascending=True,
                ignore_index=True,
                key=lambda col: col.str.lower()
            )

            is_int_cols   = metrics.dtypes[(metrics.dtypes == "int64")].index
            is_float_cols = metrics.dtypes[(metrics.dtypes == "float64")].index
            
            # compute mean and geometric mean:
            mean_scores  = metrics[is_float_cols].apply(np.mean, axis=0)
            gmean_scores = metrics[is_float_cols].apply(gmean, axis=0)
            
            metrics.loc["gmean", is_float_cols] = gmean_scores
            metrics.loc["mean", is_float_cols]  = mean_scores
            metrics.loc["mean", is_int_cols] = metrics[is_int_cols].apply(np.sum, axis=0)
            
            metrics.to_csv(out_csv)

        progress.footer(f"Done ({ratio_pct}% missing)")
        print(f"Results: {out_csv}\n", flush=True)

    # the masking ratios side by side
    if len(per_ratio) > 1:
        report.ratios(per_ratio)
    


if __name__ == "__main__":
    main()