## Reference results: UEA, 30 resamples

`tsicl_v2_uea_30_resamples.csv` holds the per-resample accuracies of TS-ICL v2 behind the multivariate classification
results of the [technical report](https://arxiv.org/abs/2612.13610): the 26 equal-length UEA datasets of
`config/datasets.yaml`, 30 resamples each (780 rows).

**Setting.** Same as UCR (`bench/ucr/reference/README.md`): imputer of the released `tsicl-v2.ckpt` (frozen),
`TSICL.classify`, `random_state=0`, fp32 (`inference_precision: fp32`, the runner's default); resample 0 is the official split, resample `i > 0` the stratified resample of
`tsml-eval` with `random_state=i`. Each channel is read either with the other channels as covariates (`cov`) or alone
(`ind`).

| Column | Content |
|---|---|
| `dataset`, `resample` | UEA dataset name and resample index (0-29) |
| `n_channels`, `length`, `n_train` | number of channels, series length, number of train series |
| `combined_cov`, `auto_cov`, `auto_pick_cov` | `combined` and `auto` test accuracy, and the kernel `auto` chose, in `cov` mode |
| `combined_ind`, `auto_ind`, `auto_pick_ind` | the same in `ind` mode |
| `minirocket` | test accuracy of MiniRocket features alone with the same ridge (baseline) |

The `last` variant was not run on UEA. The report uses `auto_cov`: averaged over the 30 resamples and then over the 26
datasets, 0.7519 (`auto_ind` 0.7462); on the official split only, 0.7552.

`bash bench/uea/run_uea.sh` with `resamples=30` and `multivariate=cov` (or `ind`) follows the same protocol; its
columns are `combined` and `auto` of the chosen mode. It was not checked against this file.
