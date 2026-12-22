"""Devices: the default device, MPS (Apple GPU), the attention fallback used on MPS, and the token budget of each
device with its out-of-memory handling. The MPS tests are skipped where MPS is not available."""
import pytest
import torch
import torch.nn.functional as F

import tsicl.model.encoder.blocks.attention as attention
from tsicl import TSICL
from tsicl.utils import inference

DUMMY_CKPT = "tests/tsicl-dummy.ckpt"
MPS = inference.mps_available()
needs_mps = pytest.mark.skipif(not MPS, reason="MPS not available")


def load_model(**kwargs) -> TSICL:
    return TSICL(model_path=DUMMY_CKPT, **kwargs)


# --- device -------------------------------------------------------------------------------------------------------

def test_resolve_device(monkeypatch):
    """None -> CUDA when available, else CPU (MPS only when asked for); an unavailable device -> CPU."""
    assert inference.resolve_device(None) == inference.default_device()
    assert inference.default_device().type in ("cuda", "cpu")
    assert inference.resolve_device("cpu") == torch.device("cpu")
    if not torch.cuda.is_available():
        assert inference.resolve_device("cuda") == torch.device("cpu")
    monkeypatch.setattr(inference, "mps_available", lambda: False)
    with pytest.warns(UserWarning, match="MPS is not available"):
        assert inference.resolve_device("mps") == torch.device("cpu")


def test_is_out_of_memory():
    assert inference.is_out_of_memory(RuntimeError("MPS backend out of memory (MPS allocated: 9.0 GB, ...)"))
    assert inference.is_out_of_memory(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    assert not inference.is_out_of_memory(RuntimeError("view size is not compatible with input tensor's size"))
    assert not inference.is_out_of_memory(ValueError("out of memory"))


# --- attention fallback (MPS) --------------------------------------------------------------------------------------

@pytest.mark.parametrize("mask", [None, "bool", "float"])
def test_math_attention_matches_sdpa(mask):
    """The plain attention used on MPS equals `scaled_dot_product_attention`, with k / v broadcast along a leading
    dimension as in the decoder cross-attention (5-D inputs)."""
    torch.manual_seed(0)
    q = torch.randn(3, 4, 2, 7, 8)          # (bs, bandwidths, heads, queries, dim)
    k, v = torch.randn(3, 1, 2, 5, 8), torch.randn(3, 1, 2, 5, 8)
    m = None
    if mask == "bool":
        m = torch.rand(3, 1, 1, 7, 5) > 0.3
        m[..., 0] = True                    # no fully masked row (NaN in both)
    elif mask == "float":
        m = torch.randn(3, 1, 1, 7, 5)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    assert torch.allclose(attention._math_attention(q, k, v, attn_mask=m), expected, atol=1e-5)


@needs_mps
def test_sdpa_mps_split_matches_cpu(monkeypatch):
    """On MPS, `sdpa` uses the plain attention split along the batch (here 1 row at a time): same output as on CPU."""
    torch.manual_seed(0)
    q = torch.randn(6, 4, 2, 7, 8)
    k, v = torch.randn(6, 1, 2, 5, 8), torch.randn(6, 1, 2, 5, 8)
    m = torch.rand(6, 1, 1, 7, 5) > 0.3
    m[..., 0] = True
    expected = attention.sdpa(q, k, v, attn_mask=m)
    monkeypatch.setattr(attention, "_MPS_MAX_SCORES", 4 * 2 * 7 * 5)    # the scores of one batch row
    got = attention.sdpa(q.to("mps"), k.to("mps"), v.to("mps"), attn_mask=m.to("mps")).cpu()
    assert torch.allclose(got, expected, atol=1e-5)


# --- token budget and out-of-memory errors ------------------------------------------------------------------------

def test_auto_budget_per_device(monkeypatch):
    """`auto`: half of the RAM on CPU, `mps_token_budget` on MPS, `cuda_token_budget` on CUDA, chosen from the device
    of the call; an int applies everywhere; None is no budget."""
    import tsicl.pipeline as pipeline
    monkeypatch.setattr(pipeline, "cpu_token_budget", lambda: 111)
    monkeypatch.setattr(pipeline, "mps_token_budget", lambda: 222)
    monkeypatch.setattr(pipeline, "cuda_token_budget", lambda *a, **kw: 333)
    model = load_model(token_budget="auto")
    for kind, expected in [("cpu", 111), ("mps", 222), ("cuda", 333)]:
        model._device = torch.device(kind)
        assert model._active_budget() == expected
    model = load_model(token_budget=1000)
    model._device = torch.device("mps")
    assert model._active_budget() == 1000
    assert load_model(token_budget=None)._active_budget() is None


def test_out_of_memory_halves_and_lowers_the_device_budget():
    """An MPS out-of-memory error halves the batch, lowers the MPS budget for good and leaves the CPU budget alone;
    any other error is raised."""
    model = load_model(token_budget=1000)
    model._device = torch.device("mps")
    model._active_budget()
    calls = []

    def fn(a, b):
        calls.append(b - a)
        if b - a > 2:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 1 GB)")
        return torch.zeros(b - a)

    out = model._run_batches(n=8, per_batch=8, tokens_per_unit=100, fn=fn)
    assert sum(len(o) for o in out) == 8
    assert calls[:3] == [8, 4, 2]
    assert model._budgets["mps"] == 200 and "cpu" not in model._budgets

    def broken(a, b):
        raise RuntimeError("view size is not compatible")
    with pytest.raises(RuntimeError, match="view size"):
        model._run_batches(n=4, per_batch=4, tokens_per_unit=100, fn=broken)


# --- forecast / impute on MPS -------------------------------------------------------------------------------------

@needs_mps
def test_forecast_impute_mps_match_cpu():
    """Forecast and imputation on MPS: same quantiles as on CPU (fp32)."""
    model = load_model()
    torch.manual_seed(0)
    x = torch.randn(5, 60).cumsum(1)
    _, f_cpu = model.forecast(x, prediction_length=12, device="cpu")
    _, f_mps = model.forecast(x, prediction_length=12, device="mps")
    assert torch.allclose(torch.as_tensor(f_cpu), torch.as_tensor(f_mps), atol=1e-4)

    x[:, 20:30] = float("nan")
    _, i_cpu = model.impute(x, device="cpu")
    _, i_mps = model.impute(x, device="mps")
    assert torch.allclose(torch.as_tensor(i_cpu), torch.as_tensor(i_mps), atol=1e-4)


@needs_mps
def test_mps_linear_fix():
    """MPS `F.linear` with a bias is wrong above 65535 rows of a 3-D input (torch 2.9); within `mps_linear_fix` it
    matches CPU, and `F.linear` is restored afterwards."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 32)
    x = torch.randn(65537, 1, 64)
    expected = lin(x)
    original = F.linear
    with inference.mps_linear_fix():
        got = lin.to("mps")(x.to("mps")).cpu()
    assert F.linear is original
    assert torch.allclose(got, expected, atol=1e-4)
