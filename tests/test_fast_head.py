"""Inference path of the rows head without redundant work (`fast_inference.py`, on by default) and the MLX backend
(`TSICL(backend="mlx")`, skipped without MLX): same forecasts as the reference path."""
import pytest
import torch

from tsicl import TSICL
from tsicl.model.icl_learning import fast_inference

DUMMY_CKPT = "tests/tsicl-dummy.ckpt"
CPU = torch.device("cpu")
# the head of the v2 checkpoints (rows, unified values, RoPE, no attention bias), small
ROWS_HEAD = {"d_model": 64, "num_blocks": 3, "nhead": 4, "dim_feedforward": 64, "use_rope": True, "rope_base": 10000,
             "attn_bias": False, "cov_mode": "rows", "var_nhead": 4, "value_mode": "unified"}


@pytest.fixture(scope="module")
def rows_ckpt(tmp_path_factory):
    """A random v2-like checkpoint. Random networks start with zero output projections (attention, FFN): every
    parameter of the heads is moved so that every block counts, and the weights are saved for every test."""
    ckpt = torch.load(DUMMY_CKPT, map_location="cpu", weights_only=False)
    config = dict(ckpt["config"])
    config["head"] = {**config["head"], **ROWS_HEAD}
    config["encoder"] = {**config["encoder"], "channel_mixing": False}
    path = tmp_path_factory.mktemp("ckpt") / "rows.ckpt"
    torch.save({"config": config}, path)
    model = TSICL(model_path=str(path))
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for net in (model.forecaster, model.imputer):
            for p in net.tf_icl.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=g))
    torch.save({"config": config, "forecaster": model.forecaster.state_dict(), "imputer": model.imputer.state_dict()},
               path)
    return str(path)


def load_model(path, **kwargs) -> TSICL:
    model = TSICL(model_path=path, **kwargs)
    assert model.forecaster.tf_icl.cov_mode == "rows"
    return model


def calls(model):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(3, 80, generator=g).cumsum(1)
    cov = torch.randn(3, 80 + 12, 2, generator=g)
    xi = x.clone()
    xi[:, 30:41] = float("nan")
    return {
        "univariate": lambda: model.forecast(x, prediction_length=12, device=CPU, tta="none")[1],
        "covariates": lambda: model.forecast(x.unsqueeze(-1), covars=cov, prediction_length=12, device=CPU,
                                             tta="none")[1],
        "impute": lambda: model.impute(xi, device=CPU)[1],
    }


@pytest.mark.parametrize("case", ["univariate", "covariates", "impute"])
def test_fast_path_equals_reference(case, monkeypatch, rows_ckpt):
    model = load_model(rows_ckpt)
    f = calls(model)[case]
    used = []
    real = fast_inference.fast_rows_forward
    monkeypatch.setattr("tsicl.model.icl_learning.icl_learning.fast_rows_forward", lambda *a: used.append(1) or real(*a))
    fast = f()
    assert used
    monkeypatch.setenv("TSICL_FAST_HEAD", "0")
    ref = f()
    torch.testing.assert_close(fast, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("case", ["univariate", "covariates", "impute"])
def test_mlx_backend_equals_torch(case, rows_ckpt):
    pytest.importorskip("mlx.core")
    torch_model = load_model(rows_ckpt)
    mlx_model = load_model(rows_ckpt, backend="mlx")
    for a, b in zip(mlx_model.forecaster.parameters(), torch_model.forecaster.parameters()):   # same weights
        assert torch.equal(a, b)
    torch_out, mlx_out = calls(torch_model)[case](), calls(mlx_model)[case]()
    torch.testing.assert_close(mlx_out, torch_out, rtol=1e-4, atol=1e-4)


def test_mlx_backend_options(rows_ckpt):
    with pytest.raises(ValueError, match="backend"):
        TSICL(model_path=rows_ckpt, backend="jax")
    pytest.importorskip("mlx.core")
    with pytest.raises(ValueError, match="mlx_dtype"):
        TSICL(model_path=rows_ckpt, backend="mlx", mlx_dtype="int8")
    with pytest.raises(ValueError, match="fp32"):
        TSICL(model_path=rows_ckpt, backend="mlx", precision="bf16")
    model = TSICL(model_path=rows_ckpt, backend="mlx")
    with pytest.warns(UserWarning, match="CPU"):
        assert model._get_device("mps") == CPU
