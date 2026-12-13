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
    return make_rows_ckpt(tmp_path_factory)


@pytest.fixture(scope="module")
def rows12_ckpt(tmp_path_factory):
    """The same with 12 blocks, the depth the feature extraction expects (`tsicl.classification`)."""
    return make_rows_ckpt(tmp_path_factory, num_blocks=12)


def make_rows_ckpt(tmp_path_factory, **head):
    """A random v2-like checkpoint. Random networks start with zero output projections (attention, FFN): every
    parameter of the heads is moved so that every block counts, and the weights are saved for every test."""
    ckpt = torch.load(DUMMY_CKPT, map_location="cpu", weights_only=False)
    config = dict(ckpt["config"])
    config["head"] = {**config["head"], **ROWS_HEAD, **head}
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


def spy_fast_path(monkeypatch) -> list:
    used = []
    real = fast_inference.fast_rows_forward
    monkeypatch.setattr("tsicl.model.icl_learning.icl_learning.fast_rows_forward", lambda *a: used.append(1) or real(*a))
    return used


def test_feature_extraction_keeps_the_reference_path(monkeypatch, rows12_ckpt):
    """The classification hooks pool the context tokens of every block: the fast path (which neither calls the
    blocks' forward nor computes the context in the last block) must step aside, for both networks."""
    model = load_model(rows12_ckpt)
    used = spy_fast_path(monkeypatch)
    x = torch.randn(4, 60, generator=torch.Generator().manual_seed(2)).numpy()
    for source in ("imputer", "forecaster"):
        feats = model.extract_features(x, device=CPU, source=source).blocks
        monkeypatch.setenv("TSICL_FAST_HEAD", "0")
        ref = model.extract_features(x, device=CPU, source=source).blocks
        monkeypatch.delenv("TSICL_FAST_HEAD")
        for name in ref:
            torch.testing.assert_close(torch.as_tensor(feats[name]), torch.as_tensor(ref[name]))
    assert not used
    assert model.forecast(torch.randn(2, 50), prediction_length=4, device=CPU, tta="none") is not None
    assert used                                     # back on the fast path once the hooks are removed


def test_chunking_keeps_the_reference_path(monkeypatch, rows_ckpt):
    """A series above the token budget runs in chunks on the reference path (the fast path would run it whole):
    same forecast as the fast path without a budget."""
    g = torch.Generator().manual_seed(3)
    x, cov = torch.randn(1, 64, 1, generator=g).cumsum(1), torch.randn(1, 64 + 8, 3, generator=g)
    run = lambda m: m.forecast(x, covars=cov, prediction_length=8, device=CPU, tta="none")[1]
    fast = run(load_model(rows_ckpt, token_budget=None))
    used = spy_fast_path(monkeypatch)
    chunked = run(load_model(rows_ckpt, token_budget=64))       # 4 rows x 72 steps = 288 tokens > 64
    assert not used
    torch.testing.assert_close(chunked, fast, rtol=1e-5, atol=1e-5)


def test_mlx_refuses_other_heads(rows_ckpt):
    """The MLX graph writes out the v2 head (LayerNorm, GELU feed-forward, Linear-GELU-Linear decoder): any other
    head stays in torch. No MLX needed for the check."""
    import torch.nn.functional as F
    from torch import nn
    from tsicl.model.icl_learning.mlx_head import mlx_unsupported

    head = load_model(rows_ckpt).forecaster.tf_icl
    assert mlx_unsupported(head) is None
    head.decoder[1] = nn.GELU(approximate="tanh")
    assert "decoder" in mlx_unsupported(head)
    head.decoder[1] = nn.GELU()
    head.tf_icl.blocks[1].activation = F.relu
    assert "GELU" in mlx_unsupported(head)
    head.tf_icl.blocks[1].activation = F.gelu
    head.var_norm[0] = nn.RMSNorm(head.var_norm[0].normalized_shape)
    assert "variables" in mlx_unsupported(head)


def test_auto_backend(rows_ckpt):
    """backend='auto' (default): MLX on Apple silicon with MLX installed, for the calls without a device; a call
    given a device runs in torch on it; bf16 or backend='torch' keep torch."""
    import importlib.util
    import platform
    import sys

    model = load_model(rows_ckpt)
    assert model.backend_option == "auto"
    if not (sys.platform == "darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx")):
        assert model.backend == "torch"
        return
    assert model.backend == "mlx"
    x = torch.randn(3, 80, generator=torch.Generator().manual_seed(4)).cumsum(1)
    on_mlx = model.forecast(x, prediction_length=12, tta="none")[1]
    assert model._mlx_call and model._budget_kind() == "mlx"
    on_cpu = model.forecast(x, prediction_length=12, device=CPU, tta="none")[1]
    assert not model._mlx_call and model._budget_kind() == "cpu"
    assert not model.forecaster.tf_icl.mlx_enabled
    torch.testing.assert_close(on_mlx, on_cpu, rtol=1e-4, atol=1e-4)
    assert load_model(rows_ckpt, backend="torch").backend == "torch"
    assert load_model(rows_ckpt, precision="bf16").backend == "torch"
