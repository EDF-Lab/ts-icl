from typing import List, Tuple
import pytest

import random
import torch

from tsicl import TSICL

DUMMY_CKPT = 'tests/tsicl-dummy.ckpt'
BATCH_SIZE = 4
NUM_SAMPLES = 10
NUM_COVARS = 3
DEFAULT_Q_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GPU_DEVICE = torch.device('cuda')
CPU_DEVICE = torch.device('cpu')



def load_model() -> TSICL:
    return TSICL(model_path = DUMMY_CKPT)

def sparse_irregular_input_list(
    num_variates: int,
    horizon_len: int = 0
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:

    def add_nans(x:torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            nb_nans = random.randint(1, len(x) - 2)
            idx = torch.randperm(len(x))[:nb_nans]
            x[idx] = torch.nan
        else:
            assert x.ndim == 2
            for jj in range(num_variates):
                nb_nans = random.randint(1, len(x) - 2)
                idx = torch.randperm(len(x))[:nb_nans]
                x[idx,jj] = torch.nan
                
        return x

    if num_variates == 1:
        inputs = [add_nans(torch.randn(random.randint(6,12))) for _ in range(NUM_SAMPLES)]
    else:
        inputs = [add_nans(torch.randn(random.randint(6,12), num_variates)) for _ in range(NUM_SAMPLES)]
    covars = [add_nans(torch.randn(len(x)+horizon_len, NUM_COVARS)) for x in inputs]

    return inputs, covars

# load dummy model
def test_instantiate_pipeline():
    assert isinstance(load_model(), TSICL)


# check .impute
@pytest.mark.parametrize(
    "use_covariate, auto_complete, replace_by_gt, squeeze_out, num_variates",
    [
        # univariate
        (False, False, False, False, 1),

        # multivariate
        (False, False, False, False, 2),

        # univariate + squeeze
        (False, False, False, True, 1),

        # multivariate + squeeze
        (False, False, False, True, 2),

        # multivariate + replace by gt
        (False, False, True, False, 2),

        # multivariate + replace by gt + squeeze
        (False, False, True, True, 2),


        # with covar
        (True, False, False, False, 1),

        # with covar + autocomplete
        (True, True, False, False, 1),

        # with covar + autocomplete + squeeze
        (True, True, False, True, 1),

        # with covar + autocomplete + replace by gt + squeeze
        (True, True, True, True, 1),

        # multivariate with multi covar
        (True, False, False, False, 2),

        # multivariate with multi covar + autocomplete
        (True, True, False, False, 2),

        # multivariate with multi covar + autocomplete + squeeze + replace by gt
        (True, True, True, True, 2),
    ]
)
def test_impute_irregular(
    use_covariate,
    auto_complete,
    replace_by_gt,
    squeeze_out,
    num_variates
):

    # instantiate pipeline
    model = load_model()
    assert isinstance(model, TSICL)

    # load sparse irregular data
    inputs, covars = sparse_irregular_input_list(num_variates)

    if not use_covariate:
        covars = None
    # else:
    #     print([x.shape for x in inputs])
    #     print([x.shape for x in covars])
    
    q_levels = DEFAULT_Q_LEVELS

    mean, quantiles = model.impute(
        inputs              = inputs,
        covars              = covars,
        batch_size          = BATCH_SIZE,
        quantile_levels     = q_levels,
        device              = GPU_DEVICE,
        allow_auto_complete = auto_complete,
        replace_by_gt       = replace_by_gt,
        squeeze_output      = squeeze_out
    )

    # check output types
    assert isinstance(mean, list)
    assert isinstance(quantiles, list)
    assert isinstance(mean[0], torch.Tensor)
    assert isinstance(quantiles[0], torch.Tensor)

    # check output len
    assert len(mean) == len(quantiles) == len(inputs)
    
    # check expected output shapes
    expected_mean_shape = [
        (len(x),)
        if (squeeze_out and num_variates==1)
        else (num_variates, len(x),) if squeeze_out
        else (num_variates, len(x),1)
        for x in inputs
    ]
    assert all([x.shape == s for x,s in zip(mean, expected_mean_shape)])

    expected_quantile_shape = [
        (len(x),len(q_levels))
        if (squeeze_out and num_variates==1)
        else (num_variates, len(x),len(q_levels))
        for x in inputs
    ]
    assert all([x.shape == s for x,s in zip(quantiles, expected_quantile_shape)])

    # check no nan
    assert all([not x.isnan().any() for x in mean])
    assert all([not x.isnan().any() for x in quantiles])

@pytest.mark.parametrize(
    "inputs, covars, q_levels",
    [
        # wrong quantile
        (torch.randn(4,10,1), None, [0.1,0.123,0.9]),

        # covar not aligned with target
        (torch.randn(4,10,1), torch.randn(4,2,12,1), DEFAULT_Q_LEVELS),

    ]
)
def test_impute_raise_error(
    inputs,
    covars,
    q_levels
):
    # instantiate pipeline
    model = load_model()
    
    with pytest.raises(ValueError):
        _ = model.impute(
            inputs=inputs,
            covars=covars,
            quantile_levels=q_levels,
            point_estimator='median'
        )

    return


# check .forecast
@pytest.mark.parametrize(
    "pred_len, use_covariate, num_variates, auto_complete, squeeze_out, past_only, covar_forecast",
    [
        # univariate
        (5, False, 1, False, False, True, False),

        # multivariate
        (5, False, 2, False, False, True, False),

        # univariate + squeeze
        (5, False, 1, False, True, True, False),

        # multivariate + squeeze
        (5, False, 2, False, True, True, False),

        # univariate + autocomplete
        (5, False, 1, True, False, True, False),

        # multivariate + autocomplete
        (5, False, 2, True, False, True, False),


        # with past-only covar
        (5, True, 1, False, False, True, False),

        # past-only covar + multivariate
        (5, True, 2, False, False, True, False),

        # past-only covar + autocomplete
        (5, True, 1, True, False, True, False),

        # past-only covar + multivariate + autocomplete
        (5, True, 2, True, False, True, False),

        # past-only covar + multivariate + squeeze
        (5, True, 2, False, True, True, False),

        # past-only covar + autocomplete + covar forecast
        (5, True, 1, True, False, True, True),
        
        # past-only covar + multivariate + autocomplete + covar forecast
        (5, True, 2, True, False, True, True),


        # known covar + multivariate + autocomplete
        (5, True, 2, True, False, False, False),

        # known covar + multivariate + autocomplete + covar forecast
        (5, True, 2, True, False, False, True),

        # known covar + multivariate + autocomplete + covar forecast + squeeze
        (5, True, 2, True, True, False, True),

    ]
)
def test_forecast_irregular(
    pred_len,
    use_covariate,
    num_variates,
    auto_complete,
    squeeze_out,
    past_only,
    covar_forecast
):
    # instantiate pipeline
    model = load_model()
    assert isinstance(model, TSICL)

    # load sparse irregular data
    inputs, covars = sparse_irregular_input_list(
        num_variates,
        horizon_len = 0 if past_only else pred_len
    )

    if not use_covariate:
        covars = None
    
    q_levels = DEFAULT_Q_LEVELS

    mean, quantiles = model.forecast(
        inputs               = inputs,
        covars               = covars,
        prediction_length    = pred_len,
        batch_size           = BATCH_SIZE,
        quantile_levels      = q_levels,
        device               = GPU_DEVICE,
        allow_auto_complete  = auto_complete,
        allow_covar_forecast = covar_forecast,
        squeeze_output       = squeeze_out
    )

    # check output types
    assert isinstance(mean, list)
    assert isinstance(quantiles, list)
    assert isinstance(mean[0], torch.Tensor)
    assert isinstance(quantiles[0], torch.Tensor)

    # check output len
    assert len(mean) == len(quantiles) == len(inputs)

    # check expected output shapes
    expected_mean_shape = [
        (pred_len,)
        if (squeeze_out and num_variates==1)
        else (num_variates, pred_len,) if squeeze_out
        else (num_variates, pred_len,1)
        for _ in inputs
    ]
    assert all([x.shape == s for x,s in zip(mean, expected_mean_shape)])

    expected_quantile_shape = [
        (pred_len,len(q_levels))
        if (squeeze_out and num_variates==1)
        else (num_variates, pred_len, len(q_levels))
        for _ in inputs
    ]
    assert all([x.shape == s for x,s in zip(quantiles, expected_quantile_shape)])

    # check no nan
    assert all([not x.isnan().any() for x in mean])
    assert all([not x.isnan().any() for x in quantiles])
    
    return

@pytest.mark.parametrize(
    "inputs, covars, pred_len, q_levels",
    [
        # wrong quantile
        (torch.randn(4,10,1), None, 2, [0.1, 0.123]),

        # no pred len
        (torch.randn(4,10,1), None, 0, DEFAULT_Q_LEVELS),

        # covar not matching context+horizon len
        (torch.randn(4,10,1), torch.randn(4,2,11,1), 5, DEFAULT_Q_LEVELS)
    ]
)
def test_forecast_raise_error(
    inputs,
    covars,
    pred_len,
    q_levels
):

    # instantiate pipeline
    model = load_model()
    
    with pytest.raises(ValueError):
        _ = model.forecast(
            inputs = inputs,
            covars = covars,
            prediction_length = pred_len,
            quantile_levels = q_levels,
            point_estimator = 'median'
        )
    
    return

# check the rollout of .forecast with known future covariates (horizon > max_target_length)
@pytest.mark.parametrize("n_chunks, remainder", [(2, 0), (2, 5)])
def test_forecast_rollout_future_covariates(n_chunks, remainder):
    """Each rollout step gets the covariates of its own chunk of the horizon: the past part grows with the
    previous chunks, and the last step sees the whole covariate window (exact multiple and shorter last chunk)."""

    model = load_model()
    context, pred_len = 20, (n_chunks - 1) * model.max_target_length + remainder
    if remainder == 0:
        pred_len = n_chunks * model.max_target_length

    seen, window = [], []
    run_forward, rollout = model._run_forward, model._rollout_f

    def spy(*args, **kwargs):
        seen.append((kwargs["series_c"].shape[-2], kwargs["prediction_length"], kwargs["covariates"].clone()))
        return run_forward(*args, **kwargs)

    def spy_rollout(*args, **kwargs):
        window.append(kwargs["covariates"].clone())   # covariate window of the whole horizon, as the rollout gets it
        return rollout(*args, **kwargs)

    model._run_forward = spy  # type: ignore[method-assign]
    model._rollout_f = spy_rollout  # type: ignore[method-assign]
    _, q = model.forecast(
        inputs            = torch.randn(1, context, 1),
        covars            = torch.randn(1, context + pred_len, 2),
        prediction_length = pred_len,
        device            = CPU_DEVICE,
        squeeze_output    = False,
    )

    assert q.shape[-2] == pred_len and not q.isnan().any()
    assert sum(p for _, p, _ in seen) == pred_len and all(p > 0 for _, p, _ in seen)
    for t_ctx, p, cov in seen:
        assert cov.shape[-2] == t_ctx + p           # covariates span the context and this step's chunk
    # every step reads its covariates from the same window, without gap or shift: the last step sees all of it
    assert len(window) == 1
    for _, _, cov in seen:
        assert torch.equal(cov, window[0][..., :cov.shape[-2], :])
    assert seen[-1][2].shape == window[0].shape

    return

# check clip / round of the TTA on every rollout step (horizon > max_target_length)
@pytest.mark.parametrize("tta", ["lite", "all"])
def test_forecast_rollout_tta_clip_round(tta):
    """The clip / round flags come from the context of the first step: the later steps read a context that ends with
    the mean of the rounded quantiles (rarely an integer), which used to switch the rounding off after the first one."""

    model = load_model()
    torch.manual_seed(0)
    context, pred_len = 30, 2 * model.max_target_length + 5
    counts = torch.randint(0, 10, (1, context, 1)).float()          # non-negative integers: clipped and rounded
    real = torch.randn(1, context, 1)                               # neither
    _, q = model.forecast(
        inputs            = torch.cat([counts, real]),
        prediction_length = pred_len,
        device            = CPU_DEVICE,
        squeeze_output    = False,
        tta               = tta,
    )
    q = torch.as_tensor(q)
    assert q.shape[-2] == pred_len and not q.isnan().any()
    assert torch.equal(q[0], q[0].round()) and (q[0] >= 0).all()   # every step, not only the first
    assert not torch.equal(q[1], q[1].round())

    return

# check .extract latent
@pytest.mark.parametrize(
    "inputs, covars, setting",
    [   
        # imputation univariate
        (torch.randn(8,10,2), None, 'imputation'),

        # forecasting univariate
        (torch.randn(8,10,2), None, 'forecasting'),

        # imputation with covar
        (torch.randn(8,10,2), torch.randn(8,1,10,1), 'imputation'),

        # forecasting with past only covar
        (torch.randn(8,10,2), torch.randn(8,1,10,1), 'forecasting'),

        # forecasting with past known covar
        (torch.randn(8,10,2), torch.randn(8,3,15,1), 'forecasting'),        
    ]
)
def test_extract_latent_simple(
    inputs,
    covars,
    setting
):
    
    # instantiate pipeline
    model = load_model()
    assert isinstance(model, TSICL)

    pred_len = 0 if setting == 'imputation' else 5

    with pytest.warns(FutureWarning, match="extract_latent is deprecated"):
        latents = model.extract_latent(
            inputs,
            covars,
            setting           = setting,
            batch_size        = BATCH_SIZE,
            device            = GPU_DEVICE,
            prediction_length = pred_len,
        )
    assert isinstance(latents, torch.Tensor)
    assert latents.ndim == 4
    assert len(latents) == len(inputs)
    assert latents.shape[1] == inputs.shape[-1]

    return

@pytest.mark.parametrize("cov_rows", [False, True])
def test_impute_auto_complete_sparse_covariates(cov_rows: bool):
    """`allow_auto_complete=True` fills the covariate's NaNs first (median, observed values kept), whatever the
    covariate mode: same reconstruction as with the covariate completed by hand. Rows-mode checkpoints (v2) used to
    skip the completion silently."""

    model = load_model()
    model._cov_rows = cov_rows

    torch.manual_seed(0)
    x = torch.randn(4, 60).cumsum(1)
    x[:, 20:35] = float("nan")
    cov = torch.randn(4, 60).cumsum(1)
    sparse = cov.clone()
    sparse[:, torch.arange(60) % 3 != 0] = float("nan")

    _, q_auto = model.impute(x, covars=sparse, allow_auto_complete=True, device=GPU_DEVICE)
    completed, _ = model.impute(sparse, point_estimator="median", replace_by_gt=True, device=GPU_DEVICE)
    _, q_hand = model.impute(x, covars=completed, device=GPU_DEVICE)
    _, q_raw = model.impute(x, covars=sparse, device=GPU_DEVICE)

    assert torch.allclose(q_auto, q_hand, atol=1e-5)
    assert not torch.allclose(q_auto, q_raw, atol=1e-5)   # the completion did change the input


@pytest.mark.parametrize("nan_fill", ["duplicates", "batch"])
def test_group_ragged_splits_high_variate_series(nan_fill: str):
    """`group_ragged=True` must split single high-variate series across variates under `token_budget`
    so OOM halving works on multivariate tasks (e.g. boomlet_* with 30-100 variates)."""

    torch.manual_seed(0)
    x = torch.randn(1, 20, 12)  # 1 series, 12 variates, length 20
    if nan_fill == "duplicates":
        x[0, 3, 0] = float("nan")
        x[0, 5:8, 4] = float("nan")

    model = TSICL(model_path=DUMMY_CKPT, group_ragged=True, token_budget=None, nan_fill=nan_fill)
    ref_p, ref_q = model.forecast(x, prediction_length=4, batch_size=64, device=CPU_DEVICE, squeeze_output=False)

    # 1 variate row = 20 + 4 = 24 tokens; budget=60 allows at most 2 variates per forward pass.
    model.token_budget = 60
    model._budgets = None
    seen_bs: list[int] = []
    orig_rollout = model._rollout_f

    def spy_rollout(*args, **kwargs):
        seen_bs.append(kwargs["series_c"].shape[0])
        return orig_rollout(*args, **kwargs)

    model._rollout_f = spy_rollout  # type: ignore[method-assign]
    got_p, got_q = model.forecast(x, prediction_length=4, batch_size=64, device=CPU_DEVICE, squeeze_output=False)

    assert seen_bs and max(seen_bs) <= 2
    assert torch.allclose(got_p, ref_p, atol=1e-5)
    assert torch.allclose(got_q, ref_q, atol=1e-5)

def test_point_estimator_defaults_to_median():
    """The pointwise output is the 0.5 quantile unless `point_estimator='mean'` is asked for."""
    import inspect
    for fn in (TSICL.forecast, TSICL.impute):
        assert inspect.signature(fn).parameters["point_estimator"].default == "median"
    model = load_model()
    x = torch.randn(200).cumsum(0)
    p_default, _ = model.forecast(x, prediction_length=12, device=CPU_DEVICE, tta="none")
    p_median, _ = model.forecast(x, prediction_length=12, device=CPU_DEVICE, tta="none", point_estimator="median")
    assert torch.equal(torch.as_tensor(p_default), torch.as_tensor(p_median))
