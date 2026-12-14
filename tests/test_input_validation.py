"""Input validation and covariate handling of `TSICL.forecast` / `impute` (from PR #29, issues reported by
@lenzone91: #2, #5, #12, #14, #16, #17, #18)."""
import copy
import warnings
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


# checkpoint download

def test_hf_repo_id_documented_and_stored():
    assert "hf_repo_id" in (TSICL.__doc__ or "")
    m = TSICL(model_path=DUMMY_CKPT, allow_auto_download=False, hf_repo_id="custom-org/custom-tsicl")
    assert m.hf_repo_id == "custom-org/custom-tsicl"


def test_download_to_its_own_path_skips_the_rename(tmp_path, monkeypatch):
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


# dict covariates

def test_mixed_dict_covariates_forecast_the_past_only_ones(v2_model: TSICL):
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


def test_dict_covariates_aligned_by_key_name(v2_model: TSICL):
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


# argument and shape validation

def test_rejects_dict_covariates_and_covars_together(v2_model: TSICL):
    inputs = [{"target": np.ones(12, dtype=np.float32), "past_covariates": {"c": np.ones(12, dtype=np.float32)}}]
    with pytest.raises(ValueError, match="not both"):
        v2_model.forecast(inputs, covars=np.ones((1, 12), dtype=np.float32), prediction_length=4, device="cpu")


def test_short_covariate_raises_value_error(v2_model: TSICL):
    with pytest.raises(ValueError, match="Covariate"):
        v2_model.forecast(np.ones(10, dtype=np.float32), covars=np.ones(8, dtype=np.float32), prediction_length=4, device="cpu")


def test_rejects_different_variate_counts_in_a_list(v2_model: TSICL):
    ragged_vars = [np.ones((12, 2), dtype=np.float32), np.ones((15, 3), dtype=np.float32)]
    with pytest.raises(ValueError, match="variate"):
        v2_model.forecast(ragged_vars, prediction_length=4, device="cpu")


def test_raw_dataframe_covariates_rejected_list_accepted(v2_model: TSICL):
    df_target = pd.DataFrame(np.ones((1, 12), dtype=np.float32))
    df_covar_raw = pd.DataFrame(np.ones((1, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="ambiguous"):
        v2_model.forecast(df_target, covars=df_covar_raw, prediction_length=4, device="cpu")

    # List of DataFrames `[df]` (shape `(covar_length, num_covariates)` per sample) works cleanly
    df_covar_sample = pd.DataFrame(np.ones((16, 2), dtype=np.float32))
    p, q = v2_model.forecast(df_target, covars=[df_covar_sample], prediction_length=4, device="cpu", squeeze_output=False)
    assert p.shape == (1, 1, 4, 1)
    assert q.shape == (1, 1, 4, 9)


def test_numeric_dtypes_mixed_lists_and_horizon_one_dict_covariates(v2_model: TSICL):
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
def test_invalid_inputs_raise_value_error(v2_model: TSICL, call_kwargs: dict):
    with pytest.raises(ValueError):
        v2_model.forecast(device="cpu", **call_kwargs)


def test_numpy_integer_arguments_accepted(v2_model: TSICL):
    x = np.ones(12, dtype=np.float32)
    p, _ = v2_model.forecast(x, prediction_length=np.int64(3), batch_size=np.int32(4), context_length=np.int64(12), device="cpu")
    assert p.shape[-1] == 3 and torch.isfinite(p).all()
    p, _ = v2_model.impute(np.array([1.0, np.nan, 3.0, 4.0] * 3, dtype=np.float32), batch_size=np.int64(2), device="cpu")
    assert torch.isfinite(p).all()
    with pytest.raises(ValueError):
        v2_model.impute(x, batch_size=0, device="cpu")


def test_v1_warns_that_past_only_covariates_are_ignored(v2_model: TSICL):
    x, cov = np.ones(12, dtype=np.float32), np.ones(12, dtype=np.float32)
    v1 = TSICL(model_path=DUMMY_CKPT, allow_auto_download=False)
    assert not v1._cov_rows
    with pytest.warns(UserWarning, match="past-only covariates are ignored"):
        v1.forecast(x, covars=cov, prediction_length=3, device="cpu")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="past-only covariates are ignored")
        v2_model.forecast(x, covars=cov, prediction_length=3, device="cpu")                 # v2 reads them
        v1.forecast(x, covars=np.ones(15, dtype=np.float32), prediction_length=3, device="cpu")   # known future
