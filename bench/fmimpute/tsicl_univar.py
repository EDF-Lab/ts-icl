import os
import sys
import warnings
from pathlib import Path
from time import time

import hydra
from omegaconf import DictConfig, OmegaConf
import yaml

from dotenv import load_dotenv
load_dotenv()

# root of the repo, for `bench.*` (whatever the working directory):
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from einops import rearrange

from bench import inference_options
from bench.fmimpute.utils.metrics import initialize_gluonts_metrics, update_gluonts_metrics
from bench.fmimpute.utils.read_results import make_table
from bench.fmimpute.utils.load import load_ts_data

from tsicl.pipeline import TSICL
from tsicl.plot import plot_sample_imputation
from tsicl.utils.scaler import CONSTANT_STD_TOL, CustomStandardScaler


def batchify(x: torch.Tensor, batch_size: int):
    """Convert list into batches of desired size."""
    for i in range(0, len(x), batch_size):
        yield x[i : i + batch_size]


# ---------------------------------------------------------------------------

def window_scaler(model: TSICL, x: torch.Tensor) -> CustomStandardScaler:
    """z-normalization of each window `(b, T, 1)` by its observed points, with the model's rule for constant
    windows: the space of `model.scaler`, computed per window (the scaler of the pipeline only holds the
    statistics of its last internal batch)."""
    scaler = CustomStandardScaler(dim=1, epsilon=1e-5, min_std=CONSTANT_STD_TOL if model.constant_std_to_one else None)
    scaler.fit(x)
    return scaler


def run_tsicl_experiment(
    raw_values,
    raw_gt,
    model: TSICL,
    output_dir: str | Path,
    batch_size: int = 32,
    chunk: int | None = None,
    quantile_levels: list[float] | None = None,
    make_plots: bool = False,
    max_nb_plots: int = 3
):
    """`chunk` windows per call of `impute` (default `batch_size`), split by the pipeline into batches of
    `batch_size` windows, or of its token budget when it has one."""

    # Set CUDA device
    device_map = "cuda" if torch.cuda.is_available() else "cpu"
    chunk = chunk or batch_size

    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    assert output_dir is not None
    Path(output_dir).mkdir(exist_ok=True)

    plot_path = Path(output_dir) / "inference_plots"
    if make_plots:
        plot_path.mkdir(exist_ok=True, parents=True)
        nb_batches = len(raw_values) // chunk + int((len(raw_values) % chunk) > 0)
        all_plots_idx = np.random.permutation(nb_batches)[:max_nb_plots]

    # initialize metrics:
    gluonts_metrics = initialize_gluonts_metrics(axis=None)

    t0 = time()
    nb_windows = 0
    plot_idx = 0
    for batch_x, batch_gt in zip(
        batchify(raw_values, batch_size=chunk),
        batchify(raw_gt, batch_size=chunk)
    ):

        mask = batch_x.isnan()

        _, batch_q = model.impute(
            inputs         = batch_x,
            batch_size     = batch_size,
            device         = torch.device( device_map ),
            denormalize    = True,
            squeeze_output = False
        )
        assert isinstance(batch_q, torch.Tensor) # b c t q
        assert batch_q.ndim == 4
        batch_q = batch_q.squeeze(1).float().cpu() # b t q

        # normalize predictions and gt by the observed points of each window:
        scaler   = window_scaler(model, batch_x)
        batch_q  = scaler.transform(batch_q)
        batch_gt = scaler.transform(batch_gt)

        gluonts_metrics = update_gluonts_metrics(
            ytrue           = batch_gt.to(device_map),
            yhat            = batch_q.to(device_map),
            evaluators      = gluonts_metrics,
            is_target_mask  = mask.to(device_map)
        )

        # make inference plot:
        if make_plots and plot_idx in all_plots_idx:

            n_iters = 1 if nb_batches > max_nb_plots else max_nb_plots

            for _ in range(n_iters):

                sample_idx = int( np.random.permutation(len(batch_q))[0] )
                y_ctx = scaler.transform(batch_x)[sample_idx].squeeze()
                fig, ax = plot_sample_imputation(
                    quantiles           = batch_q[sample_idx],
                    y_ctx               = y_ctx,
                    y_true              = batch_gt[sample_idx].squeeze(),
                    quantile_levels     = quantile_levels,
                    show_context_points = True,
                    plot_iqr            = True,
                    z_normalize         = False,
                    iqr_bands           = ( (0.3, 0.7), (0.1, 0.9) ),
                    is_blockwise        = "block" in str(output_dir)
                )
                fig.tight_layout()
                fig.savefig(plot_path / f"sample_{plot_idx}_{sample_idx}.pdf", dpi=150)
                plt.close()
        
            plot_idx +=1

        nb_windows += len(batch_q)
    
    t1 = time()

    # save metrics:
    names = list( gluonts_metrics.keys() )
    metrics = pd.DataFrame( {
        "Model"  : ["TS-ICL"],
        "Chunks" : [nb_windows]
    } | {
        name:[gluonts_metrics[name].get().mean()] for name in names
    } | {
        "Time (s)" : [t1 - t0]
    } )
    metrics.set_index("Model", inplace=True)

    # written at once: its presence marks the setting as done (resumable runs)
    tmp = Path(output_dir) / "gluonts_metrics.csv.tmp"
    metrics.to_csv( tmp )
    os.replace( tmp, Path(output_dir) / "gluonts_metrics.csv" )

    print(f"    Time (s) {metrics.get("Time (s)").values[0]}")
    print(f"    MAE {metrics.get("MAE[0.5]").values[0]}")
    print(f"    WQL {metrics.get("mean_weighted_sum_quantile_loss").values[0]}")
    print(f"    MSE {metrics.get("MSE[mean]").values[0]}")

    return

# ---------------------------------------------------------------------------


@hydra.main(version_base=None, config_path= "config", config_name="fm_impute")
def main(cfg: DictConfig):

    # 
    this_file_dir = os.path.dirname(__file__)

    # data storage path:
    fm_repo = Path( os.environ.get("FM_IMPUTE_REPO", "not_found") )
    assert fm_repo.exists()

    # get yaml:
    config_path = Path( this_file_dir ) / "config" / "tasks.yaml"
    assert config_path.exists()

    # get list of tasks:
    with open(config_path) as file:
        list_tasks = DictConfig( yaml.safe_load(file) )["tasks"]
    num_tasks  = getattr(cfg, "num_tasks", len(list_tasks))
    list_tasks = list_tasks[:num_tasks]

    list_imputation_tasks = [
        "pointwise_missing_1.pt",
        "pointwise_missing_2.pt",
        "blocks_missing_1.pt",
        "blocks_missing_2.pt"
    ]

    # inference options of the pipeline (bench/inference_options.py):
    preset_name = str(OmegaConf.select(cfg, "inference", default="legacy")).lower()
    presets = {"legacy": inference_options.LEGACY, "fast": inference_options.FAST}
    if preset_name not in presets:
        raise ValueError(f"inference={preset_name!r}: expected legacy or fast")
    inference = inference_options.read(cfg, presets[preset_name])
    if not torch.cuda.is_available():
        inference = inference_options.for_cpu(inference)

    # model, loaded once:
    model_path = Path( os.environ.get("TSICL_PATH", "not_found") )
    assert model_path.exists(), f"TSICL_PATH={model_path} not found: set it in the .env at the root of the repo"
    model = TSICL(
        model_path          = model_path,
        allow_auto_download = False,
        **inference_options.tsicl_kwargs(inference),
    )

    # context length: `auto` = the longest the checkpoint supports:
    context_length = OmegaConf.select(cfg, "context_length", default="auto")
    if context_length is None or str(context_length).lower() == "auto":
        context_length = model.max_context_length
    else:
        if int(context_length) > model.max_context_length:
            warnings.warn(f"context_length={context_length} is longer than the checkpoint's maximum, "
                          f"capped at {model.max_context_length}")
        context_length = min(int(context_length), model.max_context_length)

    # windows per call of `impute`: as many as the pipeline can batch itself (token budget), but at most
    # `chunk_tokens` context steps per call: `impute` keeps the quantiles of every head level (99) of the whole call on
    # the host, 99 x 4 bytes per step (LoopSeattle5T in one call: 21964 x 8064 steps, about 70 GB)
    chunk = inference_options.chunk(inference, int(cfg.batch_size))
    chunk_tokens = int(OmegaConf.select(cfg, "chunk_tokens", default=1 << 23))

    print(f"[Config] context_length={context_length} detrend_threshold={model.detrend_threshold} "
          f"constant_std_to_one={model.constant_std_to_one}")
    print(f"[Config] inference: {inference} ({preset_name} preset)")

    # output path:
    # (++results_name=<name> to keep the results of several checkpoints apart, default "univariate")
    expe_path = Path( this_file_dir ) / "results" / (str(getattr(cfg, "results_name", "univariate")))
    print(f"[Config] results: {expe_path}")

    # a (task, setting) whose gluonts_metrics.csv exists is skipped, unless ++overwrite=true
    overwrite = bool(cfg.get("overwrite", False))

    # loop through datasets:
    for task in list_tasks:

        # loop through imputation settings:
        for imputation_task in list_imputation_tasks:

            # get inference setting name:
            setting_name = Path(imputation_task).stem

            # prepare local output path:
            path_inference_setting = expe_path / task["name"] / setting_name

            print(f"\nTask: {task["name"]} - setting: {setting_name}")
            if (path_inference_setting / "gluonts_metrics.csv").exists() and not overwrite:
                print("    done in a previous run, skipped (++overwrite=true to recompute)")
                continue

            # 1/2 PREPARE DATA (LOAD, PREPROCESS, BUILD DATALOADERS)

            path_test = Path(fm_repo) / task["dataset_path"] / imputation_task
            assert path_test.exists()
            
            path_gt = Path(fm_repo) / task["dataset_path"] / "ground_truth.pt"
            assert path_gt.exists()

            # get sampling freq:
            sampling_freq = task["freq"]

            # extract raw values:
            raw_values = load_ts_data( path_data = path_test ) # [N, T, 1]
            raw_gt     = load_ts_data( path_data = path_gt )   # [N, T, 1]
            assert len(raw_values) == len(raw_gt)

            num_samples, raw_grid_len, nvars = raw_values.size()

            # windows longer than the context: split into s interleaved series (every s-th step), as in the paper;
            # the first T % s steps are dropped when s does not divide the length
            if raw_grid_len > context_length:
                s = -(-raw_grid_len // context_length)
                start = raw_grid_len % s
                raw_values = rearrange(raw_values[:, start:], "b (t s) 1 -> (b s) t 1", s=s)
                raw_gt     = rearrange(raw_gt[:, start:], "b (t s) 1 -> (b s) t 1", s=s)
                print(f"    windows of {raw_grid_len} steps > context {context_length}: split into {s} interleaved series")
            assert isinstance(raw_gt, torch.Tensor)

            # windows per batch without a token budget (long windows: smaller batches)
            batch_size = 1 if sampling_freq == "5T" else 16 if (sampling_freq == "10T" or sampling_freq == "15T") else cfg.batch_size
            
            # 2/2 INFERENCE LOOP

            path_inference_setting.mkdir(parents=True, exist_ok=True)
            
            # inference:
            run_tsicl_experiment(
                raw_values      = raw_values,
                raw_gt          = raw_gt,
                model           = model,
                output_dir      = path_inference_setting,
                batch_size      = batch_size,
                chunk           = (max(batch_size, min(chunk, chunk_tokens // raw_values.shape[1]))
                                   if inference["token_budget"] is not None else batch_size),
                quantile_levels = getattr(cfg, "quantile_levels", None),
                make_plots      = getattr(cfg, "make_plots", False),
                max_nb_plots    = getattr(cfg, "nb_plots", 3)
            )

            # export results:
            all_metrics = make_table(
                output_path      = expe_path,
                list_settings    = "imputation",
                metrics_filename = "gluonts_metrics.csv"
            )
            all_metrics.to_csv( expe_path / "fmimpute_tsicl_univar.csv" )

    # summary also when every setting was done in a previous run:
    if expe_path.exists():
        make_table(
            output_path      = expe_path,
            list_settings    = "imputation",
            metrics_filename = "gluonts_metrics.csv"
        ).to_csv( expe_path / "fmimpute_tsicl_univar.csv" )

    return


if __name__ == "__main__":
    main()

