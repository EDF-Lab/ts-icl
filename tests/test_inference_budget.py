"""Automatic CUDA VRAM token-budget sizing, native bf16 detection, and exact token accounting."""
from pathlib import Path

import pytest
import torch

from tsicl import TSICL, pipeline
from tsicl.utils import inference

DUMMY_CKPT = str(Path(__file__).resolve().parent / "tsicl-dummy.ckpt")
GIB = 2 ** 30


def _load_model(**kwargs) -> TSICL:
    return TSICL(model_path=DUMMY_CKPT, allow_auto_download=False, **kwargs)


def test_usable_cuda_memory_includes_pytorch_cached_allocator_headroom(monkeypatch):
    """Driver free memory plus PyTorch's own cached-but-unallocated blocks, queried on the target GPU index."""
    queried: list[tuple[str, int]] = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda idx=0: queried.append(("mem_get_info", idx)) or (4 * GIB, 16 * GIB),
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_reserved",
        lambda idx=0: queried.append(("memory_reserved", idx)) or 10 * GIB,
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        lambda idx=0: queried.append(("memory_allocated", idx)) or 1 * GIB,
    )

    assert inference.usable_cuda_memory("cuda:1") == 13 * GIB
    assert queried == [("mem_get_info", 1), ("memory_reserved", 1), ("memory_allocated", 1)]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert inference.usable_cuda_memory("cuda:0") is None


def test_cuda_token_budget_scales_with_vram_dtype_and_caps_at_auto_limit(monkeypatch):
    """Token budget scales with free VRAM and dtype (fp32 = half bf16), caps at AUTO_TOKEN_BUDGET, and >= 1."""
    monkeypatch.setattr(inference, "cuda_bf16_supported", lambda device=None: True)

    budget_4g_bf16 = inference.cuda_token_budget(free_bytes=4 * GIB, dtype=torch.bfloat16)
    budget_4g_fp32 = inference.cuda_token_budget(free_bytes=4 * GIB, dtype=torch.float32)

    assert budget_4g_bf16 == int(4 * GIB * 0.75 / inference.CUDA_BYTES_PER_TOKEN_BF16)
    assert budget_4g_bf16 < 122_880  # avoids 3 x 40,960-token OOM on 4 GiB free VRAM
    assert budget_4g_fp32 == int(4 * GIB * 0.75 / inference.CUDA_BYTES_PER_TOKEN_FP32)
    assert budget_4g_fp32 == pytest.approx(budget_4g_bf16 / 2, abs=1)

    assert inference.cuda_token_budget(free_bytes=200 * GIB, dtype=torch.bfloat16) == inference.AUTO_TOKEN_BUDGET
    assert inference.cuda_token_budget(free_bytes=0, dtype=torch.bfloat16) == 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert inference.cuda_token_budget() == inference.AUTO_TOKEN_BUDGET


def test_cuda_token_budget_accounts_for_quadratic_attention_without_fused_sdp(monkeypatch):
    """Pre-Ampere GPU forced to bf16 falls back to O(T^2) math SDPA: budget shrinks so 40,960-token series fit."""
    monkeypatch.setattr(inference, "cuda_bf16_supported", lambda device=None: False)

    linear_budget = inference.cuda_token_budget(free_bytes=16 * GIB, dtype=torch.bfloat16, seq_len=None)
    quad_budget = inference.cuda_token_budget(free_bytes=16 * GIB, dtype=torch.bfloat16, seq_len=8192)

    assert linear_budget > 300_000
    assert quad_budget < 80_000
    assert quad_budget // 40_960 == 1


def test_resolve_inference_auto_precision_checks_native_bf16_support(monkeypatch):
    """`precision='auto'` picks bf16 only on GPUs with native hardware bf16 (Ampere SM 8.0+), else fp32."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **kw: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (8, 0))
    assert inference.resolve_inference("fast")["precision"] == "bf16"

    for pre_ampere in ((7, 0), (7, 5)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0, cap=pre_ampere: cap)
        assert inference.resolve_inference("fast")["precision"] == "fp32"


def test_pipeline_active_cuda_budget_adapts_dynamically_per_gpu_and_remembers_oom_cap(monkeypatch, capsys):
    """`token_budget='auto'` tracks live VRAM per CUDA device and enforces a persistent per-GPU cap after OOM."""
    vram_by_gpu = {0: 4 * GIB, 1: 80 * GIB}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(inference, "cuda_bf16_supported", lambda device=None: True)
    monkeypatch.setattr(
        inference,
        "usable_cuda_memory",
        lambda device=None: vram_by_gpu[inference._cuda_device_index(device)],
    )

    model = _load_model(token_budget="auto", precision="bf16")

    # 4 GiB free on cuda:0 -> ~100,663 tokens -> 2 series of 40,960 (not 102 with hardcoded 2^22!)
    model._device = torch.device("cuda:0")
    assert model._units_per_batch(40_960, default=64, seq_len=8192) == 2

    # Shared GPU pressure drops free VRAM to 1 GiB -> dynamically drops to 1 series per batch
    vram_by_gpu[0] = 1 * GIB
    assert model._units_per_batch(40_960, default=64, seq_len=8192) == 1

    # Simulate an OOM on default `cuda` (normalized to `cuda:0`)
    model._device = torch.device("cuda")
    calls: list[int] = []

    def oom_above_two(a: int, b: int) -> torch.Tensor:
        calls.append(b - a)
        if b - a > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return torch.zeros(b - a)

    out = model._run_batches(4, per_batch=4, tokens_per_unit=10_000, fn=oom_above_two)
    assert sum(len(t) for t in out) == 4
    assert calls == [4, 2, 2]
    assert "[Inference] CUDA out of memory" in capsys.readouterr().out
    assert model._budgets["cuda:0"] == 20_000

    # Even if VRAM on cuda:0 rises to 80 GiB, cuda:0 and cuda stay capped at 20,000, while cuda:1 stays uncapped
    vram_by_gpu[0] = 80 * GIB
    model._device = torch.device("cuda:0")
    assert model._active_budget() == 20_000
    model._device = torch.device("cuda")
    assert model._active_budget() == 20_000

    model._device = torch.device("cuda:1")
    assert model._active_budget() == inference.cuda_token_budget(free_bytes=80 * GIB, dtype=torch.bfloat16)
    assert model._active_budget() > 1_000_000


def test_impute_and_sign_flip_count_exact_forward_tokens():
    """Imputation counts context+query length (2*T, or T+1 in univariate feature mode), and sign_flip doubles tokens."""
    recorded: list[tuple[int, int, int]] = []

    def spy_batches(model: TSICL):
        orig = model._run_batches

        def wrapped(n, per_batch, tokens_per_unit, fn, **kw):
            recorded.append((n, per_batch, tokens_per_unit))
            return orig(n, per_batch, tokens_per_unit, fn, **kw)

        model._run_batches = wrapped  # type: ignore[method-assign]

    # 1) Imputation (normal, univariate _feature_mode, and sign_flip=True)
    m_imp = _load_model(token_budget=160, group_ragged=False)
    spy_batches(m_imp)
    x_imp = torch.randn(8, 40)
    x_imp[:, 10:15] = float("nan")

    recorded.clear()
    m_imp.impute(x_imp, device="cpu")
    assert recorded == [(8, 2, 80)]

    recorded.clear()
    with m_imp._feature_mode(query_last_only=True):
        m_imp.impute(x_imp, device="cpu")
    assert recorded == [(8, 3, 41)]

    recorded.clear()
    m_imp.impute(x_imp, sign_flip=True, device="cpu")
    assert recorded == [(8, 1, 160)]

    # 2) Forecast: group_ragged=False and group_ragged=True (split_variates=True)
    x_fc = torch.randn(8, 40)
    for group_ragged in (False, True):
        m_fc = _load_model(token_budget=200, group_ragged=group_ragged)
        spy_batches(m_fc)

        recorded.clear()
        m_fc.forecast(x_fc, prediction_length=10, tta="lite", device="cpu")
        assert recorded == [(8, 4, 50)]

        recorded.clear()
        m_fc.forecast(x_fc, prediction_length=10, tta="all", device="cpu")
        assert recorded == [(8, 2, 100)]

    # 3) Forecast: group_ragged=True with split_variates=False (nan_fill='batch' + differing per-variate NaN counts)
    m_mv = _load_model(token_budget=200, group_ragged=True, nan_fill="batch")
    spy_batches(m_mv)
    x_mv = torch.randn(4, 40, 2)
    x_mv[:, 5, 0] = float("nan")       # 1 NaN in variate 0
    x_mv[:, 5:7, 1] = float("nan")     # 2 NaNs in variate 1 -> differing per-variate NaN counts

    recorded.clear()
    m_mv.forecast(x_mv, prediction_length=10, tta="lite", device="cpu")
    assert recorded == [(4, 2, 100)]

    recorded.clear()
    m_mv.forecast(x_mv, prediction_length=10, tta="all", device="cpu")
    assert recorded == [(4, 1, 200)]


def test_unused_pipeline_import_sanity():
    """Keep explicit reference to pipeline module symbols used by the budget path."""
    assert hasattr(pipeline, "cuda_token_budget")


def test_fp16_precision_is_opt_in_and_sized_like_bf16(monkeypatch):
    """`precision='fp16'` (GPUs without native bf16: V100, T4) is kept as given; `auto` never picks it, even before
    Ampere; its token budget is the bf16 one (2 bytes per element)."""
    assert inference.resolve_inference("fast", precision="fp16")["precision"] == "fp16"
    assert inference.resolve_inference("legacy", precision="fp16")["precision"] == "fp16"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **kw: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (7, 0))   # V100
    assert inference.resolve_inference("fast")["precision"] == "fp32"

    assert inference.cuda_token_budget(free_bytes=16 * GIB, dtype=torch.float16) == \
        inference.cuda_token_budget(free_bytes=16 * GIB, dtype=torch.bfloat16)


def test_fp16_model_casts_like_bf16_and_stays_close_to_fp32():
    """fp16 casts the networks as bf16 does (encodings and the output projection stay in fp32) and forecasts and
    imputes finite values close to fp32."""
    # the dummy checkpoint has no weights: the same seed gives both models the same random ones
    torch.manual_seed(0)
    with pytest.warns(UserWarning, match="without CUDA"):
        half = _load_model(precision="fp16", backend="torch")
    torch.manual_seed(0)
    full = _load_model(precision="fp32", backend="torch")
    assert half.precision == "fp16" and half.inference_dtype == torch.float16
    for net in (half.forecaster, half.imputer):
        output_projection = net.tf_icl.decoder[-1]
        assert output_projection.weight.dtype == torch.float32
        for module in net.modules():
            if module is output_projection:
                continue
            expected = torch.float32 if type(module).__name__ in inference._KEEP_FP32 else torch.float16
            assert all(p.dtype == expected for p in module.parameters(recurse=False)), type(module).__name__

    x = torch.randn(3, 96, generator=torch.Generator().manual_seed(0)).cumsum(1)
    _, q_h = half.forecast(x, prediction_length=16, device="cpu", tta="none")
    _, q_f = full.forecast(x, prediction_length=16, device="cpu", tta="none")
    assert q_h.dtype == torch.float32 and torch.isfinite(q_h).all()
    torch.testing.assert_close(q_h, q_f, rtol=0, atol=0.01 * float(x.std()))

    xi = x.clone()
    xi[:, 30:50] = float("nan")
    imp_h, _ = half.impute(xi, device="cpu")
    imp_f, _ = full.impute(xi, device="cpu")
    assert torch.isfinite(imp_h).all()
    torch.testing.assert_close(imp_h, imp_f, rtol=0, atol=0.01 * float(x.std()))
