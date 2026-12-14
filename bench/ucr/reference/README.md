## Reference results: UCR, 30 resamples

`tsicl_v2_ucr_30_resamples.csv` holds the per-resample accuracies of TS-ICL v2 behind the classification results of
the [technical report](https://arxiv.org/abs/2612.13610): all 128 univariate UCR datasets, 30 resamples each
(3,840 rows).

**Setting.** Imputer of the released `tsicl-v2.ckpt` (frozen), features and kernel ridge of `TSICL.classify`,
`random_state=0`, no length cap, fp32 (`inference_precision: fp32`, the runner's default; bf16 changes a few test
series per dataset). Resample 0 is the official train / test split; resample `i > 0` is the stratified
resample of `tsml-eval` with `random_state=i` (`resample_indices` in `bench/ucr/tsicl_ucr.py`).

| Column | Content |
|---|---|
| `dataset`, `resample` | UCR dataset name and resample index (0-29) |
| `n_train`, `n_test` | number of train and test series |
| `last`, `combined`, `auto` | test accuracy of the three `TSICL.classify` variants |
| `auto_pick` | kernel chosen by `auto` on the training set (`C`: combined layers + MiniRocket, else `G`, `P`, `A`, `M`, `TS`) |
| `minirocket` | test accuracy of MiniRocket features alone with the same ridge (baseline) |

The report uses `auto`. Averaged over the 30 resamples and then over the 112 equal-length datasets of
`config/datasets.yaml`, it gives 0.8931 (`combined` 0.8847, `last` 0.8495); on the official split only, 0.8799.

```python
import pandas as pd, yaml
df = pd.read_csv("bench/ucr/reference/tsicl_v2_ucr_30_resamples.csv")
names = yaml.safe_load(open("bench/ucr/config/datasets.yaml"))["datasets"]
per_dataset = df[df.dataset.isin(names)].groupby("dataset")[["last", "combined", "auto"]].mean()
print(per_dataset.mean())   # last 0.8495, combined 0.8847, auto 0.8931
```

**Rerunning.** `bash bench/ucr/run_ucr.sh` with `resamples=30` (and `datasets_file=datasets_128.yaml` for all 128)
writes the same columns in `bench/ucr/results/<results_name>/<dataset>/resample_<i>/metrics.csv`. On a check of 7
datasets x 3 resamples on CPU, `last` and `combined` matched this file exactly; `auto` differed by one test series
in 2 of the 21 cases (MiniRocket features are not bit-reproducible across hardware and `aeon` versions).
