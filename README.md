<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/logo-tsicl.jpeg" alt="TS-ICL architecture" width="30%" />
</div>

# TS-ICL v2: A Continuous Time Series Foundation Model for Forecasting, Imputation and Classification


[![arXiv](https://img.shields.io/badge/arXiv-2606.05878-b31b1b.svg)](https://arxiv.org/abs/2606.05878)
[![PyPI](https://img.shields.io/pypi/v/tsicl.svg)](https://pypi.org/project/tsicl)
[![test](https://github.com/EDF-Lab/ts-icl/actions/workflows/tests.yml/badge.svg)](https://github.com/EDF-Lab/ts-icl/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue.svg)](https://www.python.org/)

**Papers: TS-ICL v1 &rarr; [NeurIPS paper](https://arxiv.org/abs/2606.05878) - TS-ICL v2 &rarr; [Technical report](https://arxiv.org/pdf/2612.13610)**

**TS-ICL** is a continuous probabilistic Time Series Foundation Model (TSFM) that unifies **forecasting** and **imputation** in a single zero-shot architecture, while also learning general-purpose representations for **time series classification**.

<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/TS-ICL-v2.png" alt="TS-ICL architecture" width="80%" />
</div>

---

## Installation

```bash
pip install tsicl
```

Model checkpoints can be found on [TS-ICL's Huggingface repo](https://huggingface.co/taharnbl/TS-ICL).

**Requirements:** Python ≥ 3.12, PyTorch ≥ 2.5.1

On Apple silicon, the ICL head can run on the Apple GPU through [MLX](https://github.com/ml-explore/mlx), about 2.5x faster than PyTorch on the CPU (M1, same forecasts to ~1e-5):

```bash
pip install "tsicl[mlx]"
```

```python
model = TSICL(backend="mlx")
```

---

## Quick Start

```python
from tsicl import TSICL

model = TSICL(model_path="checkpoints/tsicl-v2.ckpt")

# Forecasting — predict the next 96 timesteps
point, quantiles = model.forecast(
    inputs            = my_series,        # e.g. 1-D numpy array or tensor
    prediction_length = 96,
    quantile_levels   = [0.1, 0.5, 0.9],
    denormalize       = True
)

# Imputation — reconstruct NaN values
point, quantiles = model.impute(
    inputs          = my_series_with_nans,
    quantile_levels = [0.1, 0.5, 0.9],
    denormalize     = True
)

# Classification — frozen imputer representations + exact-LOO kernel ridge
pred_labels = model.classify(
    train_inputs = X_train,   # (N_train, T) array or list of variable-length 1-D series
    train_labels = y_train,
    test_inputs  = X_test,
    variant      = "auto"     # "last" | "combined" | "auto"
)
```

`forecast` and `impute` return a `(point_prediction, quantile_predictions)` tuple, while `classify` returns predicted class labels (and optional decision scores / leave-one-out diagnostics). **NaN values and variable lengths are handled natively** — no manual preprocessing required.

---

## Notebooks

Step-by-step tutorials:

| Notebook | Description |
|---|---|
| [get_started_imputation.ipynb](notebooks/get_started_imputation.ipynb) | Pointwise & block missingness, covariate-aware imputation, output format, batch processing |
| [get_started_forecasting.ipynb](notebooks/get_started_forecasting.ipynb) | Univariate forecasting, partially observed look-back, covariate-aware forecasting, batch processing |
| [get_started_classification.ipynb](notebooks/get_started_classification.ipynb) | Univariate UCR classification, variable-length & missing-value series, PCA/t-SNE geometry, feature caching |

---

## Model

TS-ICL v2 processes each time series through two successive modules:

1. **Time series encoder** `𝓔`, shared independently across all channels: each channel (the target or a covariate) is encoded on its own by a Perceiver, where `M = 32` learnable latent tokens cross-attend only to its observed `(timestamp, value)` pairs, whatever their count or spacing. Any timestamp `t` is then queried from these latents via a Fourier (NeRF-style) temporal encoding, producing a local representation `H(t)` of the channel at `t`.
2. **In-context regressor** `𝓡` (12 blocks): a 2-D table of tokens with one row per channel and one column per timestamp (context and horizon). Context tokens hold `H(t)` plus the observed value; on the horizon, target query tokens hold `H(t)` only, while covariates known on the horizon keep their future values. Every block alternates:
   - **time attention**, within each row: tokens attend to the observed context of their channel (horizon queries never attend to each other), using rotary position embeddings (RoPE) computed from continuous time lags;
   - **variate attention**, within each column: the target and covariates exchange information at each timestamp.

   A linear quantile head reads the target's horizon tokens and predicts **99 quantiles** (`0.01` to `0.99`) across the entire horizon in one forward pass.

A single checkpoint (`tsicl-v2.ckpt`) contains two specialised components — one trained with masking for imputation, one with causal masking for forecasting — sharing the same architecture backbone.


---

## Performance

### Forecasting — `fev-bench`

TS-ICL is highly competitive with the best forecasting foundation models, while being **fast** at inference. TS-ICL  **efficiently leverages covariate** (when relevant) and is also **robust to sparse look-back windows**.

<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/fevbench-v2.png" alt="fev-bench results" width="80%" />
</div>

*Example — day-ahead electricity prices (fev-bench `epf_de`, `epf_pjm`), forecast with and without the load and generation forecasts as known covariates:*

<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/forecast-epf-covariates.png" alt="Electricity price forecasts with and without covariates" width="90%" />
</div>


### Imputation — `fm-impute-bench`

TS-ICL achieves **state-of-the-art imputation** across 132 univariate and 24 covariate-aware tasks, outperforming the best tabular foundation model baseline while being **~50× faster** at inference.

<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/fm-impute-bench-v2.png" alt="fm-impute-bench results" width="80%" />
</div>

*Example — a missing week of regional wind power, imputed with and without wind speed as a covariate (NMAE 0.21 vs 0.40, median over 60 weeks):*

<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/impute-wind-long-gap.png" alt="A missing week of wind power imputed with and without wind speed" width="90%" />
</div>


### Classification — UCR & UEA archives

With the network **frozen**, TS-ICL classifies time series from the pooled hidden states of its imputer, combined with MiniRocket features and a kernel ridge classifier tuned by exact leave-one-out. On the **UCR archive** (112 datasets, 30 resamples), it reaches **89.3% mean accuracy** and the **best mean rank among 32 classifiers**.

<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/cls-acc-vs-time.png" alt="UCR classification: error vs compute time" width="70%" />
</div>

*Example — t-SNE maps of two UCR gesture datasets, coloured by class: raw series, MiniRocket and TS-ICL representations (5-NN: accuracy of the 5 nearest neighbours in the map):*

<div align="center">
  <img src="https://raw.githubusercontent.com/EDF-Lab/ts-icl/main/docs/contents/cls-tsne.png" alt="t-SNE maps of TS-ICL representations on two UCR gesture datasets" width="80%" />
</div>

---

## Citation

If you use TS-ICL for research purposes, please consider citing the associated papers: the TS-ICL v2 technical report and the original TS-ICL paper.

```bibtex
@article{lenaour2026tsiclv2,
  title={TS-ICL v2: A Continuous Time Series Foundation Model for Forecasting, Imputation and Classification},
  author={Le Naour, Etienne and Nabil, Tahar and Vautier, Nicolas},
  journal={arXiv preprint arXiv:2612.13610},
  year={2026}
}

@article{lenaour2026tsicl,
  title={TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning},
  author={Le Naour, Etienne and Nabil, Tahar and Petralia, Adrien},
  journal={arXiv preprint arXiv:2606.05878},
  year={2026}
}
```

---

## Contributors

- [Etienne Le Naour](https://github.com/EtienneLnr)
- [Tahar Nabil](https://github.com/TaharNbl)
- [Adrien Petralia](https://github.com/adrienpetralia)
- [Nicolas Vautier](https://github.com/VautierNicolas)
- [Marc Héry](https://github.com/MarHery)


---

## License

TS-ICL weights and code are released under a non-commercial license, see [LICENSE](LICENSE).

## Contact

To learn more or request a commercial license, please contact us at:
tsicl-contact_at_edf.fr (replace `_at_` with @).
