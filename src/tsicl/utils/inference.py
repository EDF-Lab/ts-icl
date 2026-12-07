"""Inference options of `TSICL`: dtypes, presets (`TSICL(inference=...)`), token budgets, cast of the networks."""
import os

import torch

INFERENCE_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
_KEEP_FP32 = ("NeRFEncoding", "MultiScaleNeRFEncoding", "GaussianEncoding", "RotaryEmbedding")

# first token budget of `token_budget="auto"` on GPU, halved at each CUDA out-of-memory error
AUTO_TOKEN_BUDGET = 2 ** 22

# inference presets of `TSICL(inference=...)`, each option overridable:
# - fast (default): bf16 on GPU (`precision="auto"`: fp32 on CPU, where bf16 is about 10x slower), batches sized by a
#   token budget, ragged series grouped by length, NaNs of the context filled by observed values of the same series
#   (a forecast does not depend on the other series of its batch). Validated on fev-bench (same skill, 5x faster).
# - legacy: the former inference, fp32, batches of `batch_size` series.
INFERENCE_PRESETS = {
    "fast": dict(precision="auto", compile=False, token_budget="auto", group_ragged=True, nan_fill="duplicates",
                 cov_repair=False),
    "legacy": dict(precision="fp32", compile=False, token_budget=None, group_ragged=False, nan_fill="batch",
                   cov_repair=False),
}

# peak RAM of a forward pass in fp32, measured on CPU (~80 KB per token, less for big batches)
CPU_BYTES_PER_TOKEN = 80_000


def cpu_token_budget(ram_fraction: float = 0.5) -> int:
    """Tokens per batch that fit in `ram_fraction` of the RAM of the machine (`token_budget="auto"` on CPU: only CUDA
    out-of-memory errors are caught, on CPU the OS kills the process)."""
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        try:
            import psutil
            ram = psutil.virtual_memory().total
        except ImportError:
            ram = 16 * 2 ** 30
    return max(1, int(ram * ram_fraction / CPU_BYTES_PER_TOKEN))


def resolve_inference(inference: str = "fast", **options) -> dict:
    """The inference options of a preset (`INFERENCE_PRESETS`), with the options given instead (except None, and
    `token_budget="preset"`: None is a valid token budget, no budget), and `precision="auto"` resolved: bf16 when
    CUDA is available, else fp32."""
    name = str(inference).lower()
    if name not in INFERENCE_PRESETS:
        raise ValueError(f"inference={inference!r}: expected one of {sorted(INFERENCE_PRESETS)}")
    unknown = set(options) - set(INFERENCE_PRESETS[name])
    if unknown:
        raise TypeError(f"unknown inference options: {sorted(unknown)}")
    given = lambda k, v: v != "preset" if k == "token_budget" else v is not None  # noqa: E731
    o = dict(INFERENCE_PRESETS[name], **{k: v for k, v in options.items() if given(k, v)})
    if o["precision"] == "auto":
        o["precision"] = "bf16" if torch.cuda.is_available() else "fp32"
    return o


def cast_for_inference(
    model: torch.nn.Module,
    dtype: torch.dtype
) -> None:
    """Cast `model` in place as at training (`cast_model`), plus the output projection of the
    head in fp32 with its input upcast: the quantiles (and `sinh` after them) leave the model in
    fp32 instead of being rounded to bf16 -- same weights, only the last rounding is gone."""
    model.to(dtype)
    for module in model.modules():
        if type(module).__name__ in _KEEP_FP32:
            module.float()
    decoder = getattr(getattr(model, "tf_icl", None), "decoder", None)
    if isinstance(decoder, torch.nn.Sequential) and isinstance(decoder[-1], torch.nn.Linear):
        decoder[-1].float()
        decoder[-1].register_forward_pre_hook(lambda _m, args: tuple(a.float() for a in args))
