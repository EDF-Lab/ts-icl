"""Inference options of `TSICL`: dtypes, presets (`TSICL(inference=...)`), token budgets, cast of the networks,
devices (CPU, CUDA, MPS) and their out-of-memory errors."""
import os
from collections.abc import Generator
from contextlib import contextmanager

import torch
import torch.nn.functional as F

INFERENCE_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
_KEEP_FP32 = ("NeRFEncoding", "MultiScaleNeRFEncoding", "GaussianEncoding", "RotaryEmbedding")

# first token budget of `token_budget="auto"` on GPU, halved at each CUDA out-of-memory error
AUTO_TOKEN_BUDGET = 2 ** 22

# smallest in-layer chunk tried after out-of-memory errors on a single series (`TSICL._run_batches`)
MIN_CHUNK_TOKENS = 1024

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


# peak MPS memory of a forward pass in fp32, per counted token: ~65-75 KB forecasting, ~80-100 KB imputing (measured
# with `torch.mps.driver_allocated_memory`, 16 to 64 series of 512 and 2048 steps, Apple M-series, torch 2.9)
MPS_BYTES_PER_TOKEN = 100_000


def mps_token_budget(memory_fraction: float = 0.3) -> int:
    """Tokens per batch that fit in `memory_fraction` of the memory Metal recommends for this process
    (`torch.mps.recommended_max_memory`, about 3/4 of the RAM, shared with the CPU; `token_budget="auto"` on MPS).
    0.3: the MPS allocator keeps blocks across batches (about 1.5x the estimate), and macOS swaps instead of raising an
    out-of-memory error. On an 18 GB Mac, 0.5 still swapped; 0.3 (43k tokens) did not, at the same speed."""
    try:
        memory = torch.mps.recommended_max_memory()
    except (AttributeError, RuntimeError):
        return cpu_token_budget(memory_fraction / 2)
    return max(1, int(memory * memory_fraction / MPS_BYTES_PER_TOKEN))


@contextmanager
def mps_linear_fix() -> Generator[None, None, None]:
    """Within the block, `torch.nn.functional.linear` flattens the leading dimensions of an input on MPS (> 2-D)
    before the projection. On MPS (torch 2.9), `F.linear` with a bias returns wrong values, without error, when the
    first dimension of a >= 3-D input exceeds 65535 (relative error ~1 at (65537, 1, 512)); the 2-D call is right.
    Covers `nn.Linear`, `F.linear` and the projections inside torch (`_in_projection_packed`), which all look the
    function up at call time. Used by `TSICL._call_model` on MPS only; not thread-safe (module attribute)."""
    original = F.linear

    def linear(input, weight, bias=None):
        if input.device.type == "mps" and input.dim() > 2:
            return original(input.reshape(-1, input.shape[-1]), weight, bias).reshape(*input.shape[:-1], -1)
        return original(input, weight, bias)

    F.linear = linear
    try:
        yield
    finally:
        F.linear = original


def default_device() -> torch.device:
    """CUDA when available, else CPU. MPS (Apple GPU) is used only when asked for (`device="mps"`)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


_MPS_WARNED = False


def resolve_device(device: torch.device | str | None) -> torch.device:
    """The device of a call: `default_device()` when None; CPU in place of CUDA when CUDA is not available (silently,
    as before) and in place of MPS when MPS is not available (with a warning). MPS support is experimental: a warning,
    once per process, when MPS is used."""
    global _MPS_WARNED
    if device is None:
        return default_device()
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if device.type == "mps":
        import warnings
        if not mps_available():
            warnings.warn("device='mps' but MPS is not available: running on CPU")
            return torch.device("cpu")
        if not _MPS_WARNED:
            _MPS_WARNED = True
            warnings.warn("MPS (Apple GPU) support is experimental and still in development: results may be wrong or "
                          "slow on some inputs; check them against device='cpu'.", stacklevel=2)
    return device


def is_out_of_memory(err: BaseException) -> bool:
    """A CUDA or MPS out-of-memory error (MPS raises a plain RuntimeError, "MPS backend out of memory ...")."""
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(err, RuntimeError) and "out of memory" in str(err) and "MPS" in str(err)


def empty_cache(device: torch.device | str | None) -> None:
    """Release the cached blocks of the allocator of `device` (after an out-of-memory error)."""
    kind = torch.device(device).type if device is not None else ""
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif kind == "mps" and mps_available():
        torch.mps.empty_cache()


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
