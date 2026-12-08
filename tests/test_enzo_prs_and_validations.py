"""Regression tests for bugs and input-validation edge cases reported by Enzo (@lenzone91):
- PR #2: configurable `hf_repo_id` docstring & same-filename download path safety
- PR #4 / Issue #3: past-only covariates used directly when `allow_covar_forecast=False`
- PR #6 / Issue #5: mixed past-only + known-future dictionary covariates (key alignment & `allow_covar_forecast=True`)
- PR #24 / Issue #8: per-sample covariate masking in `PerceiverEncoder` (including `missing_len == 0` and all-NaN covariate channels)
- Issues #12, #14, #16, #17, #18: input adapter & parameter validation edge cases
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra.utils import instantiate

from tsicl import TSICL

DUMMY_CKPT = Path(__file__).resolve().parent / "tsicl-dummy.ckpt"


@pytest.fixture(scope="module")
def v2_model() -> TSICL:
    """Lightweight TSICL pipeline configured with v2 architecture flags
    (`channel_mixing=False`, `cov_mode='rows'`, `value_mode='unified'`).
    """
    m = TSICL(model_path=DUMMY_CKPT, allow_auto_download=False, inference="fast")
    cfg = copy.deepcopy(m.model_config)
    cfg["encoder"]["channel_mixing"] = False
    cfg["head"]["cov_mode"] = "rows"
    cfg["head"]["value_mode"] = "unified"
    torch.manual_seed(0)
    m.forecaster = instantiate(cfg).eval()
    m.imputer = instantiate(cfg).eval()
    m._cov_rows = True
    return m


# ---------------------------------------------------------------------------
# PR #2 (@lenzone91): hf_repo_id docstring & same-name local download safety
# ---------------------------------------------------------------------------

def test_pr2_hf_repo_id_documented_and_stored():
    assert "hf_repo_id" in (TSICL.__doc__ or "")
    m = TSICL(model_path=DUMMY_CKPT, allow_auto_download=False, hf_repo_id="custom-org/custom-tsicl")
    assert m.hf_repo_id == "custom-org/custom-tsicl"


def test_pr2_download_same_filename_does_not_fail_rename(tmp_path, monkeypatch):
    target_file = tmp_path / "tsicl-v2.ckpt"

    def fake_hf_hub_download(repo_id, filename, local_dir=None, **kwargs):
        if filename == "config.json":
            cfg_p = tmp_path / "config.json"
            cfg_p.write_text("{}")
            return str(cfg_p)
        dst = Path(local_dir) / filename
        dst.write_bytes(DUMMY_CKPT.read_bytes())
        return str(dst)

    monkeypatch.setattr("tsicl.pipeline.hf_hub_download", fake_hf_hub_download)
    m = TSICL(
        model_path=target_file,
        checkpoint_version="tsicl-v2.ckpt",
        hf_repo_id="custom-org/custom-repo",
        allow_auto_download=True,
    )
    assert isinstance(m, TSICL)
    assert target_file.exists()


# ---------------------------------------------------------------------------
# PR #24 / Issue #8 (@lenzone91): Perceiver per-sample covariate masking
# ---------------------------------------------------------------------------

def test_pr24_perceiver_masks_nan_covariates_when_equal_length(v2_model: TSICL):
    """When target and covariates have the same length (`missing_len == 0`, e.g. past-only
    covariates with `allow_covar_forecast=False` or imputation), NaN positions in covariates
    must be masked out in the Perceiver encoder rather than treated as observed 0.0 values.
    """
    enc = v2_model.forecaster.encoder
    series = torch.randn(2, 16, 1)
    coords = torch.linspace(0.0, 1.0, 16).view(1, 16, 1).expand(2, 16, 1)
    cov = torch.randn(2, 2, 16, 1)
    cov[0, 0, 4:10, 0] = float("nan")
    cov[1, 1, 0:6, 0] = float("nan")
    coords_cov = coords.unsqueeze(1).expand(2, 2, 16, 1)

    _, _, _, _, mask = enc._pad(
        series=series.clone(),
        coords=coords.clone(),
        series_covar=cov.clone(),
        coords_covar=coords_cov.clone(),
    )
    assert mask is not None
    assert mask.shape == (2, 3, 16)
    # Target channel (0) is observed everywhere
    assert mask[:, 0].all()
    # Covariate NaN spans are False only for the affected (sample, channel)
    assert not mask[0, 1, 4:10].any() and mask[1, 1, 4:10].all()
    assert not mask[1, 2, 0:6].any() and mask[0, 2, 0:6].all()

    # End-to-end Perceiver check: NaN positions must be masked, NOT encoded as observed 0.0 values
    cov_zero = cov.clone()
    cov_zero[torch.isnan(cov_zero)] = 0.0
    lat_nan, _ = enc(series=series, coords=coords, series_covar=cov.clone(), coords_covar=coords_cov, target_coords=coords)
    lat_zero, _ = enc(series=series, coords=coords, series_covar=cov_zero, coords_covar=coords_cov, target_coords=coords)
    assert not torch.allclose(lat_nan[:, 1], lat_zero[:, 1], atol=1e-6)


def test_pr24_per_sample_batch_invariance_with_equal_length_nan_covariates(v2_model: TSICL):
    """Sample 0's forecast with past-only covariates (`missing_len == 0`) must not change when
    batched together with Sample 1 whose covariate has NaNs at different timestamps.
    """
    m = copy.copy(v2_model)
    m.group_ragged = False
    torch.manual_seed(7)
    x = torch.randn(2, 20)
    cov = torch.randn(2, 20, 1)
    cov[0, 3:7, 0] = float("nan")
    cov_b = cov.clone()
    cov_b[1, 10:18, 0] = float("nan")

    _, q_solo = m.forecast(x[:1], covars=cov[:1], prediction_length=5, device="cpu", squeeze_output=False)
    _, q_batch = m.forecast(x, covars=cov_b, prediction_length=5, device="cpu", squeeze_output=False)
    assert torch.allclose(q_solo[0], q_batch[0], atol=1e-5)


def test_pr24_fully_masked_cross_attention_row_outputs_exact_zero(v2_model: TSICL):
    """A sequence whose keys are all masked out (`mask` all False) must receive 0.0 from
    `CrossAttention`, without leaking `to_out.bias`.
    """
    cross_attn = v2_model.forecaster.encoder.cross_attend_blocks[0].fn
    q = torch.randn(2, 8, cross_attn.to_out.out_features)
    k = torch.randn(2, 12, cross_attn.to_k.in_features)
    v = torch.randn(2, 12, cross_attn.to_v.in_features)
    mask = torch.ones(2, 1, 1, 12, dtype=torch.bool)
    mask[1] = False

    out = cross_attn(q, k=k, v=v, mask=mask)
    assert torch.count_nonzero(out[1]) == 0
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# PR #6 / Issue #5 (@lenzone91): Mixed past-only + known-future dict covariates
# ---------------------------------------------------------------------------

def test_pr6_mixed_dict_covariates_allow_covar_forecast_predicts_missing_channels(v2_model: TSICL):
    """With a mixed dictionary (`temp` past-only, `hour` known-future), setting
    `allow_covar_forecast=True` must forecast `temp` over the horizon while leaving `hour`'s
    supplied future values untouched.
    """
    t = np.linspace(0.0, 4.0, 24, dtype=np.float32)
    sample = [{
        "target": np.sin(t[:20]),
        "past_covariates": {
            "temp": np.cos(t[:20]) * 3.0,
            "hour": t[:20],
        },
        "future_covariates": {
            "hour": t[20:],
        },
    }]
    _, q_no_fcst = v2_model.forecast(sample, prediction_length=4, allow_covar_forecast=False, device="cpu")
    _, q_with_fcst = v2_model.forecast(sample, prediction_length=4, allow_covar_forecast=True, device="cpu")
    assert not torch.allclose(q_no_fcst, q_with_fcst, atol=1e-6)


def test_pr6_mixed_dict_covariates_aligns_key_order_across_samples(v2_model: TSICL):
    """Samples in a list of dicts whose `past_covariates` keys are inserted in different orders
    must align channels by key name rather than dictionary insertion order.
    """
    x0 = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    x1 = np.linspace(1.0, 2.0, 16, dtype=np.float32)
    a_past, b_past = np.sin(np.arange(16, dtype=np.float32)), np.cos(np.arange(16, dtype=np.float32)) * 10.0
    b_fut = np.ones(4, dtype=np.float32) * 5.0

    ordered = [
        {"target": x0, "past_covariates": {"a": a_past, "b": b_past}, "future_covariates": {"b": b_fut}},
        {"target": x1, "past_covariates": {"a": a_past, "b": b_past}, "future_covariates": {"b": b_fut}},
    ]
    swapped = [
        {"target": x0, "past_covariates": {"a": a_past, "b": b_past}, "future_covariates": {"b": b_fut}},
        {"target": x1, "past_covariates": {"b": b_past, "a": a_past}, "future_covariates": {"b": b_fut}},
    ]
    _, q_ord = v2_model.forecast(ordered, prediction_length=4, device="cpu", squeeze_output=False)
    _, q_swp = v2_model.forecast(swapped, prediction_length=4, device="cpu", squeeze_output=False)
    assert torch.allclose(q_ord, q_swp, atol=1e-6)

    mismatched_keys = [
        {"target": x0, "past_covariates": {"a": a_past}},
        {"target": x1, "past_covariates": {"other": a_past}},
    ]
    with pytest.raises(ValueError, match="past_covariates"):
        v2_model.forecast(mismatched_keys, prediction_length=4, device="cpu")


# ---------------------------------------------------------------------------
# Issues #12, #14, #16, #17, #18 (@lenzone91): Input & parameter validations
# ---------------------------------------------------------------------------

def test_issue12_rejects_conflicting_dict_covariates_and_covars_arg(v2_model: TSICL):
    inputs = [{"target": np.ones(12, dtype=np.float32), "past_covariates": {"c": np.ones(12, dtype=np.float32)}}]
    with pytest.raises(ValueError, match="not both"):
        v2_model.forecast(inputs, covars=np.ones((1, 12), dtype=np.float32), prediction_length=4, device="cpu")


def test_issue14_short_covariate_raises_descriptive_value_error(v2_model: TSICL):
    with pytest.raises(ValueError, match="Covariate"):
        v2_model.forecast(np.ones(10, dtype=np.float32), covars=np.ones(8, dtype=np.float32), prediction_length=4, device="cpu")


def test_issue16_rejects_inconsistent_num_variates_in_list(v2_model: TSICL):
    ragged_vars = [np.ones((12, 2), dtype=np.float32), np.ones((15, 3), dtype=np.float32)]
    with pytest.raises(ValueError, match="variate"):
        v2_model.forecast(ragged_vars, prediction_length=4, device="cpu")


def test_issue18_dataframe_covariates_disambiguation_message_and_list_support(v2_model: TSICL):
    df_target = pd.DataFrame(np.ones((1, 12), dtype=np.float32))
    df_covar_raw = pd.DataFrame(np.ones((1, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="ambiguous"):
        v2_model.forecast(df_target, covars=df_covar_raw, prediction_length=4, device="cpu")

    # List of DataFrames `[df]` (shape `(covar_length, num_covariates)` per sample) works cleanly
    df_covar_sample = pd.DataFrame(np.ones((16, 2), dtype=np.float32))
    p, q = v2_model.forecast(df_target, covars=[df_covar_sample], prediction_length=4, device="cpu", squeeze_output=False)
    assert p.shape == (1, 1, 4, 1)
    assert q.shape == (1, 1, 4, 9)


def test_issue17_numeric_dtypes_mixed_lists_and_len1_dict_covariates(v2_model: TSICL):
    # Integer and float64 tensors should work without dtype errors
    for arr in (torch.arange(12, dtype=torch.float64), torch.arange(12, dtype=torch.int64)):
        p, _ = v2_model.forecast(arr, prediction_length=3, device="cpu")
        assert torch.isfinite(p).all()

    # Mixed list of Tensor + ndarray
    p_mix, _ = v2_model.forecast([torch.ones(12), np.ones(12)], prediction_length=3, device="cpu")
    assert torch.isfinite(p_mix).all()

    # Empty dict `past_covariates: {}` treated cleanly as no covariates
    p_empty_cov, _ = v2_model.forecast(
        [{"target": np.ones(12, dtype=np.float32), "past_covariates": {}}],
        prediction_length=3,
        device="cpu",
    )
    assert torch.isfinite(p_empty_cov).all()

    # Dictionary future_covariates with prediction_length=1 (shape (1,) must not fail 1D check)
    for cov_rows in (True, False):
        m = copy.copy(v2_model)
        m._cov_rows = cov_rows
        p_h1, _ = m.forecast(
            [{
                "target": np.ones(12, dtype=np.float32),
                "past_covariates": {"temp": np.ones(12, dtype=np.float32)},
                "future_covariates": {"temp": np.ones(1, dtype=np.float32)},
            }],
            prediction_length=1,
            device="cpu",
            squeeze_output=False,
        )
        assert p_h1.shape == (1, 1, 1, 1) and torch.isfinite(p_h1).all()


@pytest.mark.parametrize(
    "call_kwargs",
    [
        {"inputs": np.ones(10, dtype=np.float32), "covars": [], "prediction_length": 4},
        {"inputs": np.ones((0, 10), dtype=np.float32), "prediction_length": 4},
        {"inputs": np.ones((2, 10, 0), dtype=np.float32), "prediction_length": 4},
        {"inputs": np.ones(10, dtype=np.float32), "covars": torch.tensor(1.0), "prediction_length": 4},
        {"inputs": np.ones(10, dtype=np.float32), "covars": torch.ones(1, 1, 1, 14, 1), "prediction_length": 4},
        {"inputs": np.full(10, np.inf, dtype=np.float32), "prediction_length": 4},
        {"inputs": np.array([1.0, 2.0, 3.0, np.nan, np.nan], dtype=np.float32), "context_length": 2, "prediction_length": 4},
        {"inputs": np.ones(10, dtype=np.float32), "prediction_length": 4, "batch_size": 0},
        {"inputs": np.ones(10, dtype=np.float32), "prediction_length": 4, "batch_size": -2},
        {"inputs": np.ones(10, dtype=np.float32), "prediction_length": 4, "context_length": 0},
        {"inputs": np.ones(10, dtype=np.float32), "prediction_length": 4, "context_length": -3},
        {"inputs": np.ones(10, dtype=np.float32), "prediction_length": True},
    ],
)
def test_issue17_invalid_edge_cases_raise_value_error(v2_model: TSICL, call_kwargs: dict):
    with pytest.raises(ValueError):
        v2_model.forecast(device="cpu", **call_kwargs)
