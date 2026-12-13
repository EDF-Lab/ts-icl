"""In-layer chunking (`TSICLNetwork.set_chunk_tokens`): a series whose target and covariate rows go through the model
together, above the token budget, runs in chunks inside the network, with the same values."""
from pathlib import Path

import pytest
import torch
from hydra.utils import instantiate

from tsicl import TSICL

CPU = torch.device("cpu")


def _small_v2_config() -> dict:
    """The v2 architecture (covariates as rows, unified values, rope, no channel mixing), small."""
    encoder = {
        "_target_": "tsicl.model.encoder.PerceiverEncoder", "input_dim": 1, "num_channels": 1, "num_latents": 8,
        "hidden_dim": 32, "latent_dim": 16, "depth": 2, "latent_heads": 2, "latent_dim_head": 16,
        "bottleneck_index": 0, "cross_heads": 2, "cross_dim_head": 16, "max_pos_encoding_freq": 10, "num_freq": 16,
        "scales": [7, 8, 11], "mlp_feature_dim": 32, "decoder_ff": False, "encode_geo": True,
        "include_pos_in_value": False, "use_geglu": False, "perc_freq_tokens": 0.2,
        "headwise_attn_output_gate": False, "use_kl": False, "channel_mixing": False,
    }
    head = {
        "_target_": "tsicl.model.icl_learning.ICLearningCrossAttn", "d_model": 32, "num_blocks": 12, "nhead": 2,
        "dim_feedforward": 32, "cross_heads": 2, "cross_dim_head": 16, "dropout": 0, "activation": "gelu",
        "norm_first": True, "use_rope": True, "rope_base": 10000, "start_quantile": 0.01, "end_quantile": 0.99,
        "nb_quantiles": 99, "quantile_median": 49, "attn_bias": False, "cov_mode": "rows", "var_nhead": 2,
        "value_mode": "unified",
    }
    return {"encoder": encoder, "head": head, "_target_": "tsicl.TSICLNetwork", "apply_asinh_transform": True,
            "detrend_threshold": 0.5, "constant_std_to_one": True, "max_context_len": 512, "max_target_len": 64}


@pytest.fixture(scope="module")
def v2_ckpt(tmp_path_factory) -> Path:
    """A random small v2 checkpoint. Every weight is perturbed: zero-initialized projections would hide a path."""
    torch.manual_seed(0)
    config = _small_v2_config()
    states = {}
    for name in ("forecaster", "imputer"):
        net = instantiate(config)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.05 * torch.randn_like(p))
        states[name] = net.state_dict()
    path = tmp_path_factory.mktemp("ckpt") / "tsicl-v2-small.ckpt"
    torch.save({"config": config, **states}, path)
    return path


def _series(C: int, T: int = 300, H: int = 24, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """One target (1, T) and C covariates known on the horizon (1, T + H, C), with NaNs."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, T, generator=g).cumsum(1)
    x[0, 50:60] = float("nan")
    cov = torch.randn(1, T + H, C, generator=g).cumsum(1)
    cov[0, 100:120, 0] = float("nan")
    return x, cov


def _rows_per_block_call(model: TSICL) -> list[int]:
    """Batch size (rows) of every call of the first ICL block of both networks."""
    seen: list[int] = []
    for net in (model.forecaster, model.imputer):
        net.tf_icl.tf_icl.blocks[0].register_forward_hook(lambda m, a, kw, o: seen.append(kw["q"].shape[0]),
                                                          with_kwargs=True)
    return seen


@pytest.mark.parametrize("task", ["forecast", "impute"])
def test_chunked_same_values(v2_ckpt: Path, task: str):
    """A unit above the token budget (1 target + 7 covariates: 8 rows) runs by chunks of rows: same quantiles."""
    x, cov = _series(C=7)
    H = 24
    ref_model = TSICL(model_path=str(v2_ckpt), token_budget=None)
    model = TSICL(model_path=str(v2_ckpt), token_budget=1000)     # about 3 rows of 324 tokens per chunk
    seen = _rows_per_block_call(model)

    if task == "forecast":
        kw = dict(covars=cov, prediction_length=H, device=CPU)
    else:
        kw = dict(covars=cov[:, :x.shape[1]], device=CPU)
    _, ref = getattr(ref_model, task)(x, **kw)
    _, got = getattr(model, task)(x, **kw)

    assert seen and max(seen) < 8, seen                          # the 8 rows were split
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)
    for net in (model.forecaster, model.imputer):                # chunking is off after the call
        assert net.encoder.chunk_tokens is None and net.tf_icl.chunk_tokens is None


def test_network_chunks_every_stage(v2_ckpt: Path):
    """`set_chunk_tokens` at network level, down to one row / one time step per chunk: same output."""
    model = TSICL(model_path=str(v2_ckpt), token_budget=None)
    net = model.forecaster
    torch.manual_seed(1)
    B, K, T, ctx = 2, 4, 40, 30
    series = torch.randn(B, ctx, 1)
    coords = torch.linspace(0, 1, T)[None, :ctx, None].repeat(B, 1, 1)
    target = torch.linspace(0, 1, T)[None, :, None].repeat(B, 1, 1)
    covar = torch.randn(B, K - 1, T, 1)
    covar[0, 1, 5:9] = float("nan")
    kw = dict(series=series, coords=coords, target_coords=target, series_covar=covar,
              coords_covar=target[:, None].repeat(1, K - 1, 1, 1), grid_len=T)
    with torch.no_grad():
        ref = net(**kw)[0]
        for tokens in (1, 7, 64):
            net.set_chunk_tokens(tokens)
            got = net(**kw)[0]
            net.set_chunk_tokens(None)
            assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5), tokens


def test_oom_on_one_series_retries_in_chunks(v2_ckpt: Path, capsys):
    """An out-of-memory error on a single series, without a token budget, is retried with smaller chunks."""
    x, cov = _series(C=7)
    model = TSICL(model_path=str(v2_ckpt), token_budget=None)
    _, ref = model.forecast(x, covars=cov, prediction_length=24, device=CPU)

    net = model.forecaster
    original = net.forward
    limit = 2600     # 8 rows x 324 tokens = 2592: fails unless chunked

    def forward(*args, **kwargs):
        chunk = net.tf_icl.chunk_tokens
        if chunk is None or chunk > limit // 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return original(*args, **kwargs)

    net.forward = forward  # type: ignore[method-assign]
    _, got = model.forecast(x, covars=cov, prediction_length=24, device=CPU)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)
    assert "retrying in chunks of" in capsys.readouterr().out


def test_feature_extraction_is_not_chunked(v2_ckpt: Path):
    """The classification hooks expect one call of every block per batch: no chunking in feature mode, whatever
    the token budget."""
    torch.manual_seed(2)
    X = torch.randn(6, 3, 80).numpy()                            # 6 series, 3 channels: covariates as rows
    ref = TSICL(model_path=str(v2_ckpt), token_budget=None).extract_features(X, device=CPU)
    model = TSICL(model_path=str(v2_ckpt), token_budget=100)
    for net in (model.forecaster, model.imputer):
        net.set_chunk_tokens = lambda tokens: (_ for _ in ()).throw(AssertionError("chunked")) \
            if tokens is not None else None                      # type: ignore[method-assign]
    got = model.extract_features(X, device=CPU)
    for k in ref.blocks:
        assert torch.allclose(torch.as_tensor(got.blocks[k]), torch.as_tensor(ref.blocks[k]), atol=1e-5), k
