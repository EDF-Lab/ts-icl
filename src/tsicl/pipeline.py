import os
from collections.abc import Generator
from numbers import Integral
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Literal, Tuple
from warnings import warn

import numpy as np
import torch
from einops import rearrange, repeat
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from hydra.utils import instantiate

from .model.network import TSICLNetwork
from .utils import batchify, complete_nans, make_grid
from .utils.cov_repair import repair_covariates
from .utils.data_adapter import check_dict_covariate_lengths, validate_covar_inputs, validate_target_inputs
from .utils.inference import (
    AUTO_TOKEN_BUDGET, INFERENCE_DTYPES, MIN_CHUNK_TOKENS, _cuda_device_index, cast_for_inference,
    cpu_token_budget, cuda_token_budget, empty_cache, is_out_of_memory, mps_linear_fix, mps_token_budget,
    resolve_device, resolve_inference, usable_cuda_memory,
)
from .utils.scaler import CONSTANT_STD_TOL, CustomStandardScaler, LinearDetrender, znorm_nan
from .utils.tta import pipeline_options as resolve_tta
from .utils.task_utils import prepare_context_tensors


class TSICL:
    """Main interface for TS-ICL (Time Series In-Context Learning) foundation model.

    Support both imputation and forecasting tasks.

    Parameters
    ----------
    model_path : str or Path, optional, default=None
        Path to the pre-trained model checkpoint file.

        - If provided and the file exists, it's loaded directly.
        - If provided but the file doesn't exist and `allow_auto_download` is true, the version
          specified by `checkpoint_version` is downloaded from Hugging Face Hub (repo: 'taharnbl/TS-ICL')
          to this path.
        - If `None` (default), the version specified by `checkpoint_version` is downloaded from
          Hugging Face Hub (repo: 'taharnbl/TS-ICL') and cached locally in the default
          Hugging Face cache directory (typically `~/.cache/huggingface/hub`).

    allow_auto_download : bool, default=True
        Whether to allow automatic download if the pretrained checkpoint cannot be found at the
        specified `model_path`.

    checkpoint_version : str, default='tsicl-v2.ckpt'
        Specifies which version of the pre-trained model checkpoint to use when `model_path`
        is `None` or points to a non-existent file (and `allow_auto_download` is true).
        Checkpoints are downloaded from https://huggingface.co/taharnbl/TS-ICL.

    inference : {'fast', 'legacy'}, default='fast'
        Preset of the inference options below (`INFERENCE_PRESETS`); each option given overrides it.
        `fast`: `precision='auto'`, `token_budget='auto'`, `group_ragged=True`, `nan_fill='duplicates'`.
        `legacy`: the former inference, `precision='fp32'`, `token_budget=None`, `group_ragged=False`,
        `nan_fill='batch'`.

    precision : {'auto', 'fp32', 'bf16', 'fp16'}, optional
        Dtype of the forward pass. `auto`: bf16 when CUDA is available with native hardware bf16 support
        (Ampere SM 8.0+), else fp32 (bf16 is about 10x slower on CPU, emulated on pre-Ampere GPUs, untested on MPS).
        `fp16`: the fast option on GPUs without native bf16 (pre-Ampere: V100, T4), never chosen by `auto`; on
        Ampere and later, prefer bf16 (same speed, wider range). Chosen once, when the model is loaded.

    compile : bool, optional
        `torch.compile` the networks (experimental).

    token_budget : int, 'auto' or None, default: the preset's
        Batches sized by their number of tokens instead of `batch_size` series (None: no budget). `auto`, chosen
        at each call from its device: sized from available GPU VRAM up to 2^22 tokens on CUDA (`cuda_token_budget`),
        half of the RAM on CPU (`cpu_token_budget`), a share of the memory Metal recommends on MPS
        (`mps_token_budget`). An int applies on any device. On CUDA and MPS, each out-of-memory error halves the
        batch and lowers the budget of that device for good. A single series above the budget (its target and
        covariate rows go through the model together) runs in chunks of the budget inside the network, with the same
        values; an out-of-memory error on it halves the chunks.

    group_ragged : bool, optional
        Forecasting: series of different lengths batched by groups of one length, each forecast as if alone.

    nan_fill : {'batch', 'duplicates'}, optional
        Forecasting: NaNs of the context filled by observed values of the same series (`duplicates`), or dropped up
        to the fewest NaNs of the batch (`batch`, the former behaviour: a forecast depends on its batch).

    cov_repair : bool, optional
        Forecasting with dict inputs: partially missing covariates repaired (`tsicl.utils.cov_repair`).

    hf_repo_id : str, optional, default='taharnbl/TS-ICL'
        Hugging Face Hub repository the checkpoint (`checkpoint_version`) is downloaded from. Ignored when
        `model_path` is an existing local file.

    backend : {'auto', 'torch', 'mlx'}, default='auto'
        `'auto'`: `'mlx'` on Apple silicon when MLX is installed (`pip install 'tsicl[mlx]'`), with fp32 and
        without `compile`, and when the MLX code reproduces the head; `'torch'` otherwise. With `'auto'`, MLX runs the
        calls whose `device` is left to its default (None); a call given a device (`'cpu'`, `'mps'`) runs in torch
        on that device. `backend` gives the backend chosen.
        `'mlx'` (Apple silicon): the ICL head (variable and time attention blocks, final
        norm, decoder) runs in MLX on the Apple GPU, the encoder in torch on the CPU in fp32; the `device` argument
        of the methods is then ignored (CPU). On an M1: about 2.5x faster than the torch CPU path (1.8-2.1x with
        covariates), forecasts equal to ~1e-5. Needs fp32 for the torch part and no `compile`. A head that the MLX
        code does not reproduce stays in torch, with a warning (`mlx_head.mlx_unsupported`). Series above the token
        budget (the MPS one: `token_budget="auto"` gives a share of the memory Metal recommends) and feature
        extraction run in torch on the CPU, by the reference path.

    mlx_dtype : {'float32', 'float16', 'bfloat16'}, default='float32'
        dtype of the MLX head. `'float16'`: about 15-20 % faster again on an M1, +0.15 % WQL on a load benchmark.
    """

    # inference options
    precision: str = "fp32"
    inference_dtype: torch.dtype = torch.float32
    compile: bool = False
    _compile_failed: bool = False
    token_budget: int | str | None = None
    _chunking: bool = True                   # in-layer chunking of a unit above the budget (`_run_batches`)
    _feature_cache = None              # tsicl.classification.FeatureCache of `classify`
    group_ragged: bool = False
    nan_fill: str = "batch"
    cov_repair: bool = False
    cov_min_span: int | None = None
    backend: str = "torch"          # the backend chosen (`_setup_backend`): "torch" or "mlx"
    backend_option: str = "torch"   # as asked: "auto", "torch" or "mlx"
    _mlx_call: bool = False         # the current call runs its head in MLX (`_get_device`)

    def __init__(
        self,
        model_path: str | Path | None = None,
        checkpoint_version: str = "tsicl-v2.ckpt",
        allow_auto_download: bool = True,
        detrend_threshold: float | None | Literal["auto"] = "auto",
        constant_std_to_one: bool | str = "auto",
        inference: Literal["fast", "legacy"] = "fast",
        precision: Literal["auto", "fp32", "bf16", "fp16"] | None = None,
        compile: bool | None = None,
        token_budget: int | Literal["auto", "preset"] | None = "preset",
        group_ragged: bool | None = None,
        nan_fill: Literal["batch", "duplicates"] | None = None,
        cov_repair: bool | None = None,
        cov_min_span: int | None = None,
        backend: Literal["auto", "torch", "mlx"] = "auto",
        mlx_dtype: Literal["float32", "float16", "bfloat16"] = "float32",
        hf_repo_id: str | None = None
    ):

        self.model_path          = model_path
        self.hf_repo_id          = hf_repo_id
        self.allow_auto_download = allow_auto_download
        self.checkpoint_version  = checkpoint_version

        # load model:
        self._load_model()

        # inference options: the preset, with the options given instead
        o = resolve_inference(
            inference, precision=precision, compile=compile, token_budget=token_budget, group_ragged=group_ragged,
            nan_fill=nan_fill, cov_repair=cov_repair
        )
        if o["precision"] in ("bf16", "fp16") and not torch.cuda.is_available():
            warn(f"TSICL(precision={o['precision']!r}) without CUDA: slower than fp32 on CPU, untested on MPS")
        self.inference = str(inference).lower()
        self.inference_options = o
        self._setup_inference(o["precision"], o["compile"], o["token_budget"], o["group_ragged"])
        self._setup_backend(backend, mlx_dtype)

        if o["nan_fill"] not in ("batch", "duplicates"):
            raise ValueError(f"nan_fill should be 'batch' or 'duplicates', received {o['nan_fill']!r}")
        self.nan_fill = o["nan_fill"]
        self.cov_repair = bool(o["cov_repair"])
        self.cov_min_span = cov_min_span

        self.detrend_threshold: float | None = (
            getattr(self.forecaster, "detrend_threshold", None)
            if detrend_threshold == "auto" else detrend_threshold # type: ignore
        )

        self.constant_std_to_one: bool = bool(
            getattr(self.forecaster, "constant_std_to_one", False)
            if constant_std_to_one == "auto" else constant_std_to_one
        )

        # feature extraction (`_feature_mode`): query only the last grid point of a univariate imputation
        self._query_last_only: bool = False

    # ---------------
    # CORE UTILS
    # ---------------

    @contextmanager
    def _feature_mode(self, query_last_only: bool = True) -> Generator[None, None, None]:
        """Imputer as a feature extractor (`extract_features`, `classify`), restored on exit.

        - No linear detrending: it erases trend classes (SyntheticControl: 0.81 accuracy with it, 0.997 without).
        - With `query_last_only`, a univariate imputation queries the last grid point only: the context tokens of a
          series imputed alone never attend to the queries, so its context features are the same for half the tokens.
          With covariates the target attends to the covariates' queries, and the whole grid is kept.
        """
        saved = self.detrend_threshold, self._query_last_only, self._chunking
        # no in-layer chunking: the feature hooks expect one call of every block per batch
        self.detrend_threshold, self._query_last_only, self._chunking = None, bool(query_last_only), False
        try:
            yield
        finally:
            self.detrend_threshold, self._query_last_only, self._chunking = saved
    
    @staticmethod
    def _count_hub_download(repo_id: str) -> None:
        """Requests `config.json` of the Hub repo, so that the load is counted as a download."""
        try:
            hf_hub_download(repo_id = repo_id, filename = "config.json", etag_timeout = 2)
        except Exception:
            pass

    def _load_model(
        self
    ) -> None:
        """Load a model from a given path or download it if not available.

        Credits: TabICL repo, https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_sklearn/regressor.py

        It uses `model_path` and `checkpoint_version` to determine the source.
         - If `model_path` is specified and exists, it's used directly.
         - If `model_path` is specified but doesn't exist (and auto-download is enabled),
           the version specified by `checkpoint_version` is downloaded to `model_path`.
         - If `model_path` is None, the version specified by `checkpoint_version` is downloaded
           from Hugging Face Hub and cached in the default Hugging Face cache directory.

        Raises
        ------
        AssertionError
            If the checkpoint doesn't contain the required 'config' or 'state_dict' keys.

        ValueError
            If a checkpoint cannot be found or downloaded based on the settings.
        """

        hf_repo_ID = getattr(self, "hf_repo_id", None) or "taharnbl/TS-ICL"
        filename = self.checkpoint_version

        if self.model_path is None:
            
            try:
                model_path = Path( hf_hub_download(
                    repo_id          = hf_repo_ID,
                    filename         = filename,
                    local_files_only = True
                ) )
            except LocalEntryNotFoundError:
                if self.allow_auto_download:
                    print(f"Checkpoint '{filename}' not cached.\n Downloading from Hugging Face Hub ({hf_repo_ID}).\n")
                    model_path = Path( hf_hub_download(
                        repo_id  = hf_repo_ID,
                        filename = filename
                    ) )
                else:
                    raise ValueError(
                        f"Checkpoint '{filename}' not cached and automatic download is disabled.\n"
                        f"Set allow_auto_download=True to download the checkpoint from Hugging Face Hub ({hf_repo_ID})."
                    )
            if self.allow_auto_download:
                self._count_hub_download(hf_repo_ID)
            if model_path:
                checkpoint = torch.load(model_path, map_location = "cpu", weights_only = True)
        
        else:
            model_path = Path(self.model_path) if isinstance(self.model_path, str) else self.model_path

            if model_path.exists():
                checkpoint = torch.load(model_path, map_location = "cpu", weights_only = False)
            else:
                if self.allow_auto_download:
                    print(
                        f"Checkpoint not found at '{model_path}'.\n"
                        f"Downloading '{filename}' from Hugging Face Hub ({hf_repo_ID}) to this location.\n"
                    )
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path = hf_hub_download(
                        repo_id  = hf_repo_ID,
                        filename = filename,
                        local_dir = model_path.parent
                    )
                    if Path(cache_path).resolve() != model_path.resolve():
                        Path(cache_path).rename(model_path)
                    self._count_hub_download(hf_repo_ID)
                    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
                else:
                    raise ValueError(
                        f"Checkpoint not found at '{model_path}' and automatic download is disabled.\n"
                        f"Either provide a valid checkpoint path, or set allow_auto_download=True to download "
                        f"'{filename}' from Hugging Face Hub ({hf_repo_ID})."
                    )
        
        assert "config" in checkpoint, "The checkpoint doesn't contain the model configuration."

        # instantiate models:
        self.model_config = checkpoint["config"]
        self.forecaster: TSICLNetwork = instantiate( self.model_config )
        self.imputer: TSICLNetwork = instantiate( self.model_config )

        # context / target lengths:
        self.max_context_length: int = self.model_config["max_context_len"]
        self.max_target_length: int  = self.model_config["max_target_len"]

        # grid lengths:
        self._grid_len_imputation  = self.max_context_length
        self._grid_len_forecasting = self.max_context_length + self.max_target_length

        # load weights:
        if "forecaster" in checkpoint:
            self.forecaster.load_state_dict(checkpoint["forecaster"])
        else:
            print("The checkpoint doesn't contain the forecaster state, init as a random model")
        if "imputer" in checkpoint:
            self.imputer.load_state_dict(checkpoint["imputer"])
        else:
            print("The checkpoint doesn't contain the imputer state, init as a random model")
        
        self.forecaster.eval()
        self.imputer.eval()
        self._cov_rows = getattr(self.forecaster.tf_icl, "cov_mode", "fusion") == "rows"

    def _setup_inference(
        self,
        precision: str,
        compile: bool,
        token_budget: int | str | None,
        group_ragged: bool
    ) -> None:
        """Inference options: dtype, `torch.compile`, batch size in tokens, ragged batching."""

        if precision not in INFERENCE_DTYPES:
            raise ValueError(f"precision should be one of {sorted(INFERENCE_DTYPES)}, received {precision!r}")
        self.precision = precision
        self.inference_dtype = INFERENCE_DTYPES[precision]
        if self.inference_dtype != torch.float32:
            for model in (self.forecaster, self.imputer):
                cast_for_inference(model, self.inference_dtype)

        self.compile = bool(compile)
        self._compiled: Dict[int, Callable] = {}
        if self.compile:
            warn("TSICL(compile=True) is experimental: wrong forecasts were seen on fev-bench, do not use it for results")
        if self.compile:
            from torch import _dynamo
            # one graph per input structure (covariates or not, joint rows, ...): above the
            # default of 8 dynamo would silently fall back to eager
            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)

        if token_budget not in (None, "auto") and not (isinstance(token_budget, int) and token_budget > 0):
            raise ValueError(f"token_budget should be a positive int, 'auto' or None, received {token_budget!r}")
        self.token_budget = token_budget
        # current budget in tokens per device (`cpu`, `mps`, `mlx`, or `cuda:<index>`), lowered by out-of-memory
        # errors on that device (`_active_budget`); on CUDA with `auto`, `cuda_token_budget` is re-evaluated from
        # live VRAM and capped by any recorded OOM limit in `_budgets`
        self._budgets: Dict[str, int] = {}
        self._call_vram_bytes: int | None = None
        self.group_ragged = bool(group_ragged)

    def _setup_backend(self, backend: str, mlx_dtype: str) -> None:
        """backend='mlx': the ICL head's blocks and decoder in MLX on the Apple GPU, the encoder in torch on the CPU
        (fp32). See `tsicl.model.icl_learning.mlx_head`. backend='auto': 'mlx' when it is available and applies
        (silently 'torch' otherwise), for the calls without a device (`_get_device`)."""

        if backend not in ("auto", "torch", "mlx"):
            raise ValueError(f"backend should be 'auto', 'torch' or 'mlx', received {backend!r}")
        self.backend_option, self.backend = backend, "torch"
        if backend == "torch" or (backend == "auto" and not self._mlx_possible()):
            return
        if self.precision != "fp32" or self.compile:
            raise ValueError("backend='mlx' runs the torch part in fp32 without compile: set its dtype with mlx_dtype")
        from .model.icl_learning.mlx_head import install_mlx
        installed = []
        for name in ("forecaster", "imputer"):
            model = getattr(self, name, None)
            reason = install_mlx(model, mlx_dtype) if model is not None else "no network"
            if reason is None:
                installed.append(name)
            elif backend == "mlx" and model is not None:
                warn(f"backend='mlx': the {name} stays in torch ({reason})")
        if installed:
            self.backend = "mlx"

    def _mlx_possible(self) -> bool:
        """backend='auto': Apple silicon, MLX installed, fp32 and no compile (MLX needs both)."""
        import importlib.util
        import platform
        import sys
        return (sys.platform == "darwin" and platform.machine() == "arm64" and self.precision == "fp32"
                and not self.compile and importlib.util.find_spec("mlx") is not None)

    def _set_mlx(self, enabled: bool) -> None:
        """MLX head of the networks on or off for the current call (`ICLearningCrossAttn.mlx_enabled`)."""
        for name in ("forecaster", "imputer"):
            head = getattr(getattr(self, name, None), "tf_icl", None)
            if head is not None and getattr(head, "_mlx_head", None) is not None:
                head.mlx_enabled = enabled

    def _call_model(self, model: TSICLNetwork, **kwargs):
        """Forward pass of `model`, compiled if `compile=True` (eager after a compilation error). On MPS, within
        `mps_linear_fix` (wrong `F.linear` results above 65535 rows otherwise)."""
        if torch.device(getattr(self, "_device", None) or "cpu").type == "mps":
            with mps_linear_fix():
                return self._call_model_on_device(model, **kwargs)
        return self._call_model_on_device(model, **kwargs)

    def _call_model_on_device(self, model: TSICLNetwork, **kwargs):

        if self.compile and not self._compile_failed:
            compiled = self.__dict__.setdefault("_compiled", {})
            fn = compiled.get(id(model))
            if fn is None:
                fn = compiled[id(model)] = torch.compile(model, dynamic=True)
            try:
                return fn(**kwargs)
            except Exception as err:
                if is_out_of_memory(err):
                    raise
                self._compile_failed = True
                warn(f"torch.compile failed ({type(err).__name__}: {err}), eager mode from now on")
        return model(**kwargs)

    def _num_icl_heads(self) -> int:
        """Number of attention heads in the ICL Transformer blocks (fallback: 8)."""
        try:
            return int(self.forecaster.tf_icl.tf_icl.blocks[0].attn.num_heads)
        except Exception:
            return 8

    def _forward_seq_len(
        self,
        raw_len: int,
        is_forecast: bool,
        prediction_length: int,
        has_covar: bool,
        max_missing: int | None = None,
    ) -> int:
        """Peak sequence length (`query_coords` length) processed by one forward pass of `TSICLNetwork`.

        Forecasting runs context + horizon (capped at `this_context_length + max_target_length` across rollout
        steps). Imputation concatenates `coords_c` and `coords_t`, so each row has `2 * raw_len` tokens unless
        univariate `_feature_mode` queries only the last grid point (`raw_len + 1`), or only the missing steps are
        queried (`replace_by_gt=True`, `max_missing`: the largest number of missing steps of a row, `raw_len +
        max_missing`)."""
        if is_forecast:
            if prediction_length <= self.max_target_length:
                return min(raw_len, self.this_context_length) + prediction_length
            return min(raw_len + prediction_length, self.this_context_length + self.max_target_length)
        if not has_covar and getattr(self, "_query_last_only", False):
            return raw_len + 1
        if max_missing is not None:
            return raw_len + min(raw_len, max(1, int(max_missing)))
        return 2 * raw_len

    def _active_budget(self, seq_len: int | None = None) -> int | None:
        """Token budget of the device of the current call. `auto`: half of the RAM on CPU, a share of the memory
        Metal recommends on MPS (`mps_token_budget`), or a share of usable VRAM on CUDA (`cuda_token_budget`, capped
        at `AUTO_TOKEN_BUDGET`); each lowered by the out-of-memory errors on its device (`_run_batches`)."""
        if self.token_budget is None:
            return None
        kind = self._budget_kind()
        if self._budgets is None:
            self._budgets = {}
        if self.token_budget != "auto":
            if kind not in self._budgets:
                self._budgets[kind] = int(self.token_budget)
            return self._budgets[kind]
        if kind.startswith("cuda"):
            dev = torch.device(getattr(self, "_device", None) or "cuda")
            live = cuda_token_budget(
                dev,
                dtype=self.inference_dtype,
                seq_len=seq_len,
                free_bytes=getattr(self, "_call_vram_bytes", None),
                num_heads=self._num_icl_heads(),
            )
            cap = self._budgets.get(kind)
            return min(live, cap) if cap is not None else live
        if kind not in self._budgets:
            if kind in ("mlx", "mps"):
                # mlx: the torch part runs on the CPU, the head (most of the memory) on the Apple GPU through MLX
                self._budgets[kind] = mps_token_budget()
            elif kind == "cpu":
                self._budgets[kind] = cpu_token_budget()
            else:
                self._budgets[kind] = AUTO_TOKEN_BUDGET
        return self._budgets[kind]

    def _units_per_batch(self, tokens_per_unit: int, default: int, seq_len: int | None = None) -> int:
        """Number of units (series, or samples of a joint forecast) per batch."""
        budget = self._active_budget(seq_len=seq_len)
        if budget is None:
            return max(1, int(default))
        return max(1, budget // max(1, int(tokens_per_unit)))

    def _run_batches(
        self,
        n: int,
        per_batch: int,
        tokens_per_unit: int,
        fn: Callable[[int, int], torch.Tensor],
        seq_len: int | None = None,
    ) -> List[torch.Tensor]:
        """`fn(start, stop)` over `[0, n)` by slices of `per_batch` units; a slice that runs out of
        CUDA or MPS memory is halved and retried (the token budget of the device, if any, is lowered for good).

        A unit above the token budget (one series with many variables: its target and covariate rows go through the
        model together) runs in chunks of the budget inside the network (`TSICLNetwork.set_chunk_tokens`, same
        values); a single unit that runs out of memory is retried with chunks halved, down to
        `MIN_CHUNK_TOKENS`."""
        device = getattr(self, "_device", None)
        kind = self._budget_kind()
        label = kind.split(":", 1)[0].upper()
        tokens_per_unit = max(1, int(tokens_per_unit))
        budget = self._active_budget(seq_len=seq_len)
        chunk = budget if (self._chunking and budget is not None and tokens_per_unit > budget) else None
        out, i = [], 0
        try:
            while i < n:
                k = min(per_batch, n - i)
                self._set_chunk_tokens(chunk)
                try:
                    out.append(fn(i, i + k))
                    i += k
                except RuntimeError as err:     # torch.cuda.OutOfMemoryError is a RuntimeError
                    if not is_out_of_memory(err):
                        raise
                    if k == 1:
                        # a single unit: smaller chunks inside the network
                        smaller = (chunk or tokens_per_unit) // 2
                        if not self._chunking or smaller < MIN_CHUNK_TOKENS:
                            raise
                        empty_cache(device)
                        chunk = smaller
                        current = (self._budgets or {}).get(kind, budget)
                        if current is not None and self._budgets is not None:
                            budget = self._budgets[kind] = min(current, chunk)
                        self._call_vram_bytes = None
                        print(f"[Inference] {label} out of memory with 1 series ({tokens_per_unit:,d} tokens): "
                              f"retrying in chunks of {chunk:,d} tokens", flush=True)
                        continue
                    empty_cache(device)
                    per_batch = max(1, k // 2)
                    current = (self._budgets or {}).get(kind, budget)
                    if current is not None and self._budgets is not None:
                        budget = self._budgets[kind] = min(current, per_batch * tokens_per_unit)
                    self._call_vram_bytes = None
                    print(f"[Inference] {label} out of memory with {k} series ({k * tokens_per_unit:,d} "
                          f"tokens): retrying by {per_batch}" + (f", token budget now {budget:,d}" if budget else ""),
                          flush=True)
        finally:
            self._set_chunk_tokens(None)
        return out

    def _set_chunk_tokens(self, tokens: int | None) -> None:
        """In-layer chunking of the networks (`TSICLNetwork.set_chunk_tokens`), None: off."""
        for name in ("forecaster", "imputer"):
            net = getattr(self, name, None)
            if net is not None and hasattr(net, "set_chunk_tokens"):
                net.set_chunk_tokens(tokens)
    
    def _get_quantile_indices(
        self,
        quantile_levels: List[float]
    ) -> List[int]:
        """Get the indices of selected quantiles in TS-ICL's output head.

        Parameters
        -----------
        quantile_levels : List[float]
            Selected quantile levels in (0, 1).
        
        Returns
        -------
        quantile_indices : List[int]
            List of quantile indices for slicing the output head.

        Raises
        ------
        ValueError
            If a quantile_level is not in the output distribution.
        """
        
        # get model quantiles from forecaster (same for imputer):
        start_quantile = self.forecaster.tf_icl.start_quantile
        end_quantile   = self.forecaster.tf_icl.end_quantile
        nb_quantiles   = self.forecaster.tf_icl.nb_quantiles

        self.training_quantile_levels = np.linspace(
            start_quantile * 100, 
            end_quantile * 100, 
            nb_quantiles
        ).tolist()

        # EDF-Lab/ts-icl issue #22: an empty list gave NaN point forecasts, duplicates weighed twice in the mean.
        # Levels are matched within a tolerance: 100 * 0.07 is not 7.0 in floating point.
        levels = [float(q) for q in quantile_levels]
        if len(levels) == 0:
            raise ValueError("`quantile_levels` is empty: ask for at least one level, e.g. [0.1, 0.5, 0.9]")
        if len({round(q, 6) for q in levels}) != len(levels):
            raise ValueError(f"`quantile_levels={quantile_levels}` holds duplicates: give each level once")
        grid = np.asarray(self.training_quantile_levels) / 100
        quantile_indices = []
        for q in levels:
            j = int(np.abs(grid - q).argmin())
            if abs(grid[j] - q) > 1e-6:
                raise ValueError(
                    f"Misspecified arg `quantile_levels={quantile_levels}`: {q} is not one of the model's levels "
                    f"[{grid[0]:g}, {grid[1]:g}, ..., {grid[-1]:g}]"
                )
            quantile_indices.append(j)

        return quantile_indices

    def _decile_indices(self) -> List[int]:
        """Indices of the levels closest to 0.1, 0.2, ..., 0.9 in the model's quantile grid."""
        head = self.forecaster.tf_icl
        grid = np.linspace(head.start_quantile, head.end_quantile, head.nb_quantiles)
        return sorted({int(np.abs(grid - d / 10).argmin()) for d in range(1, 10)})

    def _median_index(self) -> int:
        """Index of the 0.5 level (or the closest one) in the model's quantile grid."""
        head = self.forecaster.tf_icl
        grid = np.linspace(head.start_quantile, head.end_quantile, head.nb_quantiles)
        return int(np.abs(grid - 0.5).argmin())

    def _get_device(self, device: torch.device | str | None) -> torch.device:
        """The device of a call (`resolve_device`: CUDA when available by default, MPS when asked for, CPU
        otherwise), kept for the token budget."""

        mlx = self.backend == "mlx" and (self.backend_option == "mlx" or device is None)
        if mlx:
            # the torch part (encoder, value tokens) on the CPU, the head on the Apple GPU through MLX
            if device is not None and torch.device(device).type != "cpu":
                warn(f"backend='mlx': the torch part runs on the CPU, not on {device}")
            device = torch.device("cpu")
        else:
            # backend='auto' and a device given: torch on that device
            device = resolve_device(device)
        self._mlx_call = mlx
        self._set_mlx(mlx)
        self._device = device
        return device

    def _budget_kind(self) -> str:
        """Key of the token budget of the current call: its device type (`cuda:<index>` on CUDA),
        "mlx" for a call with the MLX head."""
        if self._mlx_call:
            return "mlx"
        dev = torch.device(getattr(self, "_device", None) or "cpu")
        if dev.type == "cuda":
            return f"cuda:{_cuda_device_index(dev)}"
        return dev.type
    
    # ---------------
    # ADAPTER UTILS
    # ---------------

    def input_adapter(
        self,
        inputs,
        covars: list | torch.Tensor | np.ndarray | None = None,
        batch_size: int = 32
    ):
        """Preprocess raw inputs of different formats to standardized TS-ICL inputs.
        
        Parameters
        ----------
        inputs
            See `TSICL.impute` or `TSICL.forecast`.
        
        covars : optional
            See `TSICL.impute` or `TSICL.forecast`.
        
        batch_size : int
            The mini batch size used for prediction.

        Returns
        -------
        inputs : List[torch.Tensor] or torch.Tensor
            Preprocessed inputs as Tensors of shape `(batch, seq_len, 1)`.
            If multiple variables to predict, all are stacked in the batch dimension.

        covars : List[torch.Tensor] or torch.Tensor or None
            Preprocessed covariates, if any, of shape `(batch, num_covariates, covar_seq_len, 1)`.

        num_var : int
            Number of target variables now hidden in batch dimension.
        
        num_batches : int
            The total number of mini batches to process.
        
        is_tensor : bool
            Whether the returned inputs are torch Tensor.

        has_covar : bool
            Whether the returned inputs have covariates.
        """

        if isinstance(inputs, list) and len(inputs) == 0:
            raise ValueError("`inputs` is an empty list: give at least one series")
        
        # make sure covariates are in covars. EDF-Lab/ts-icl issue #11: only the first sample was looked at, so
        # covariates given for later samples were silently ignored (or an assertion failed, in the other order)
        if isinstance(inputs, list) and isinstance(inputs[0], dict):
            flags = [isinstance(x, dict) and any(k in x for k in ("past_covariates", "future_covariates")) for x in inputs]
            if any(flags):
                # EDF-Lab/ts-icl issue #12: covariates in the dicts and in `covars` too, `covars` was silently replaced
                if covars is not None:
                    raise ValueError("give the covariates either in the dict inputs or in `covars`, not both")
                if not all(flags):
                    missing = [i for i, f in enumerate(flags) if not f]
                    raise ValueError(
                        f"covariates are given for some samples only (none for samples {missing[:10]}"
                        f"{'...' if len(missing) > 10 else ''}): give the same covariates to every sample of a call, "
                        f"or forecast the two groups in separate calls"
                    )
                covars = [{k:v for k,v in x.items() if k != "target"} for x in inputs]

        # prepare inputs (targets):
        num_batches, is_tensor, num_var, inputs = validate_target_inputs(inputs, batch_size = batch_size)

        # prepare covariates:
        is_cov_tensor, covars = validate_covar_inputs(covars, keep_past_only=self._cov_rows)

        # covar setting:
        has_covar = covars is not None

        # small check:
        if has_covar:
            # covars is now a tensor (bs, c, t, 1) or a list of tensors (c, t, 1)
            # EDF-Lab/ts-icl issue #15: covariates were repeated whenever their batch size divided the number of
            # series, pairing them with the wrong samples. They are shared only by the variates of one sample.
            if isinstance(covars, torch.Tensor) and (len(covars) != len(inputs)):
                if len(covars) * num_var != len(inputs):
                    raise ValueError(
                        f"{len(covars)} covariate samples for {len(inputs) // max(num_var, 1)} target samples "
                        f"({num_var} variate(s) each): `inputs` and `covars` need the same batch size"
                    )
                covars = repeat(covars, "n c t 1 -> (n b) c t 1", b = num_var)

            if isinstance(covars, list):
                assert len(covars) == len(inputs)
                if len(covars[0]) != len(inputs[0]):
                    assert all([len(x) != len(y) for x,y in zip(covars, inputs)])
                    assert all([len(x) == 1 for x in covars])
                    covars = [repeat(x, "1 c t 1 -> b c t 1", b = len(inputs[0])) for x in covars]

            # safety checks:
            assert len(covars) == len(inputs)
            assert is_cov_tensor == is_tensor
            

        return inputs, covars, num_var, num_batches, is_tensor, has_covar

    # ---------------
    # TASK UTILS
    # ---------------

    def _get_context_target_coords_f(
        self,
        grid: torch.Tensor,
        series_c: torch.Tensor,
        horizon_len: int,
        covariates: torch.Tensor | None = None,
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Extract context and target tensors of the forecasting task.

        Parameters
        ----------
        grid : torch.Tensor
            Raw time grid of shape `(bs, T_grid, 1)`.

        series_c : torch.Tensor
            Tensor of past values of shape `(bs, T, 1)`.

        horizon_len : int
            Prediction length.

        covariates : torch.Tensor, optional
            Tensor of covariates of shape `(bs, C, T_cov, 1)`
            where T_cov=T (past-only) or T_cov=T+H (fully observed).

        allow_auto_complete : bool
            If True, will impute missing values in lookback and covariates before forecasting.

        allow_covar_forecast : bool
            If True, will forecast past-only covariates and use it as extended context.
        
        Returns
        -------
        out : Dict[str, torch.Tensor]
            Dict with keys `coords_c` (context coordinates), `coords_t` (target coordinates),
            `series_c` (context values), `series_t` (target values),
            `covar_c` (context covariates, if any), `covar_t` (target covariates, if any).
        """
        
        if allow_auto_complete:

            if series_c.isnan().any():
                imputed_lookback, _ = self.impute(
                    inputs              = series_c,
                    batch_size          = len(series_c),
                    device              = self._device,
                    denormalize         = True,
                    point_estimator     = "median",
                    replace_by_gt       = True,
                    squeeze_output      = False
                ) # (b t 1)
                assert isinstance(imputed_lookback, torch.Tensor)
                series_c = imputed_lookback.to(series_c.device).squeeze(1)
                # imputed_lookback has shape (b c t 1) with c=1
                # (c is already in batch dim at this stage)
            # (rows-mode checkpoints, v2, read NaN covariates as they are, but completing them is asked for here)
            if isinstance(covariates, torch.Tensor) and covariates.isnan().any():
                list_imputed_covar = []
                for c in range(covariates.shape[-3]):
                    imputed_covariates, _ = self.impute(
                        inputs              = covariates[...,c,:,:],
                        batch_size          = len(covariates),
                        device              = self._device,
                        denormalize         = True,
                        point_estimator     = "median",
                        replace_by_gt       = True,
                        squeeze_output      = False
                    ) # (b 1 t 1)
                    list_imputed_covar.append(imputed_covariates)
                covariates = torch.cat(list_imputed_covar, dim=1).to(covariates.device)
        
        has_covar       = isinstance(covariates, torch.Tensor)
        covar_on_future = False

        lookback_len = min(series_c.shape[1], self.this_context_length)

        grid_threshold = self.max_context_length
        coords_c = grid[:,(grid_threshold-lookback_len):grid_threshold]
        coords_t = grid[:,grid_threshold:(grid_threshold+horizon_len)]

        # handle covar:
        if has_covar:

            # past-only (context length) or known on the horizon too (context + horizon length); EDF-Lab/ts-icl
            # issue #14: shorter covariates failed later with an IndexError
            cov_len, src_len = covariates.shape[-2], series_c.shape[-2]
            if cov_len not in (src_len, src_len + horizon_len):
                raise ValueError(
                    f"Covariate of seq len {cov_len} does not match context len {src_len} "
                    f"or context+horizon len {src_len + horizon_len}"
                )
            covar_on_future = cov_len > src_len
            # EDF-Lab/ts-icl issue #3: checkpoints without covariate rows (v1) read covariates on the horizon only
            if not (covar_on_future or allow_covar_forecast or self._cov_rows):
                warn(
                    "past-only covariates are ignored by this checkpoint (v1): use a v2 checkpoint, or "
                    "allow_covar_forecast=True to forecast them first"
                )

            # get covariates on the horizon only:
            covar_t = covariates[..., -horizon_len:, :] if covar_on_future else None

            # get covariates on the lookback (max_context_len) only:
            covariates_c = covariates[..., :-horizon_len, :] if covar_on_future else covariates
            covariates_c = covariates_c[..., -lookback_len:,:] #
            assert covariates_c is not None

            # covariates_c: (b, c, t, 1)

            # optionally, forecast past-only covariates and use as GT:
            if (not covar_on_future) and (allow_covar_forecast):
                # EDF-Lab/ts-icl issue #21: the nested call reset `this_context_length` to the model maximum,
                # so later target batches no longer respected the caller's `context_length`
                saved_context_length = self.this_context_length
                try:
                    covar_t, _ = self.forecast(
                        inputs            = rearrange(covariates_c, "b c t 1 -> b t c"),
                        prediction_length = horizon_len,
                        batch_size        = len(covariates_c),
                        context_length    = saved_context_length,
                        device            = self._device,
                        denormalize       = True,
                        point_estimator   = "median",
                        squeeze_output    = False
                    )
                finally:
                    self.this_context_length = saved_context_length
                covar_on_future = True
                assert isinstance(covar_t, torch.Tensor)
                covar_t = covar_t.to(series_c.device)
            elif covar_on_future and allow_covar_forecast:
                # EDF-Lab/ts-icl issue #5: dict inputs mixing past-only and known-future covariates (rows mode: the
                # past-only ones are NaN on the horizon). The flag forecasts those channels; it was ignored here
                assert isinstance(covar_t, torch.Tensor)
                past_only = covar_t.isnan().all(dim=-2).squeeze(-1)  # (b, c)
                if past_only.any():
                    saved_context_length = self.this_context_length
                    try:
                        pred, _ = self.forecast(
                            inputs            = covariates_c.squeeze(-1)[past_only],    # (n, t)
                            prediction_length = horizon_len,
                            batch_size        = int(past_only.sum()),
                            context_length    = saved_context_length,
                            device            = self._device,
                            denormalize       = True,
                            point_estimator   = "median",
                            squeeze_output    = False
                        )
                    finally:
                        self.this_context_length = saved_context_length
                    assert isinstance(pred, torch.Tensor)
                    covar_t = covar_t.clone()
                    covar_t[past_only] = pred.squeeze(1).to(covar_t)       # (n, h, 1)
        else:
            covariates_c, covar_t = None, None

        # make sure we don't exceed max context len:
        series_c = series_c[:,-lookback_len:]
        # EDF-Lab/ts-icl issue #17: a context window with no observation left after the truncation
        if ((~series_c.isnan()).sum(dim=1) == 0).any():
            raise ValueError(
                f"the context window of length {lookback_len} has no observation for at least one series"
            )

        out = prepare_context_tensors(
            grid        = coords_c,
            series_c    = series_c,
            covariates  = covariates_c,
            fill_nans   = self.nan_fill == "duplicates"
        )
        out["coords_t"] = coords_t

        if covar_on_future:
            assert isinstance(covar_t, torch.Tensor)
            out["covar_t"] = covar_t # (bs, C, query_seq_len, 1)

        return out
    
    def _get_context_target_coords_i(
        self,
        grid: torch.Tensor,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None = None,
        allow_auto_complete: bool = False,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Extract context and target tensors of the imputation task.

        Parameters
        ----------
        grid : torch.Tensor
            Raw time grid of shape `(bs, T_grid, 1)`.

        series_c : torch.Tensor
            Tensor of context values of shape `(bs, T, 1)`.

        covariates : torch.Tensor, optional
            Tensor of covariates of shape `(bs, c, T, 1)`.

        allow_auto_complete : bool, default=`False`
            Allow imputation of the missing covariates, if any, and use the reconstructed covariates
            to impute the target time series.
        
        Returns
        -------
        out : Dict[str, torch.Tensor]
            Dict with keys `coords_c` (context coordinates), `coords_t` (target coordinates),
            `series_c` (context values), `series_t` (target values),
            `covar_c` (context covariates, if any), `covar_t` (target covariates, if any).
        """

        # grid (bs, T, 1)
        seq_len   = series_c.shape[1]
        grid      = grid[:,:seq_len,:]

        if isinstance(covariates, torch.Tensor) and covariates.shape[-2] != seq_len:
            raise ValueError(
                f"Target and covariate have different seq lengths {series_c.shape} vs {covariates.shape}"
            )

        # optionally, use TS-ICL to fill missing values in the covariates:
        # (rows-mode checkpoints, v2, read NaN covariates as they are, but completing them is asked for here)
        if allow_auto_complete and isinstance(covariates, torch.Tensor) and covariates.isnan().any():
            list_imputed_covar = []
            for c in range(covariates.shape[-3]):
                imputed_covariates, _ = self.impute(
                    inputs              = covariates[...,c,:,:],
                    batch_size          = len(covariates),
                    device              = self._device,
                    denormalize         = True,
                    point_estimator     = "median",
                    replace_by_gt       = True,
                    squeeze_output      = False
                ) # (b t 1)
                list_imputed_covar.append(imputed_covariates)
            covariates = torch.cat(list_imputed_covar, dim=1).to(covariates.device)
        
        out = prepare_context_tensors(
            grid       = grid,
            series_c   = series_c,
            covariates = covariates
        )

        # set targets:
        # (NB: we query the entire grid, context + missing points)
        out["coords_t"] = grid # (bs, seq_len, 1)
        if isinstance(covariates, torch.Tensor):
            out["covar_t"] = covariates   # (bs, C, query_seq_len, 1)
        elif self._query_last_only:
            out["coords_t"] = grid[:, -1:] # feature extraction only (`_feature_mode`)
            return out

        # `replace_by_gt`: the outputs at the observed steps are replaced by the observed values, so only the missing
        # steps are queried (`_query_missing_index`); `_predict_batch` puts the outputs back on the whole grid
        query_missing = kwargs.get("replace_by_gt", False) and kwargs.get("query_missing", True)
        index = self._query_missing_index(series_c) if query_missing else None
        if index is not None:
            out["query_index"], out["grid_full"] = index, grid
            out["coords_t"] = grid.gather(1, index[..., None])                                  # (bs, n_q, 1)
            if isinstance(covariates, torch.Tensor):
                out["covar_full"] = covariates
                out["covar_t"] = covariates.gather(
                    2, index[:, None, :, None].expand(-1, covariates.shape[1], -1, covariates.shape[-1]))

        return out

    @staticmethod
    def _query_missing_index(series_c: torch.Tensor) -> torch.Tensor | None:
        """Grid steps to query in an imputation with `replace_by_gt=True`, `(bs, n_q)`, or None for the whole grid.

        The queries of the ICL head never attend to each other (they read the context only), and the variable
        attention mixes the rows of one step only: a missing step's imputation does not depend on which other steps are
        queried. Each row queries its missing steps, in time order, then observed steps up to `n_q` (the largest
        number of missing steps of the batch, at least 1), whose outputs are replaced by the observed values. Off with
        `TSICL_QUERY_MISSING=0`, or when some row is missing at every step (nothing to save)."""
        if os.environ.get("TSICL_QUERY_MISSING", "1") == "0":
            return None
        missing = torch.isnan(series_c[..., 0])                                                 # (bs, T)
        n_q = max(1, int(missing.sum(dim=1).max()))
        if n_q >= missing.shape[1]:
            return None
        # missing steps first, each group in time order (stable sort)
        return torch.argsort((~missing).to(torch.int32), dim=1, stable=True)[:, :n_q]

    # ---------------
    # MAIN UI
    # ---------------

    @torch.no_grad()
    def extract_latent(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | None = None,
        setting: Literal["imputation", "forecasting"] = "imputation",
        batch_size: int = 64,
        device: torch.device | str | None = None,
        prediction_length: int = 0
    ) -> torch.Tensor | List[torch.Tensor]:
        """
        Encoder-level latent tokens of each series: the output of the Perceiver encoder (the `num_latents` latent
        tokens after its self-attention layers), before the in-context transformer. Token-level and unpooled.

        .. deprecated::
            `extract_latent` will be removed in a future release. For representations of time series (e.g.
            classification), use `extract_features`.

        Unlike `extract_features`, which pools the hidden states of the imputer's in-context transformer for
        classification, this works with either network (`setting`), takes covariates and a prediction length, and
        keeps the pipeline's preprocessing (detrending and scaling as configured).

        Parameters
        ----------
        inputs
            See `TSICL.impute` or `TSICL.forecast`.

        covars : optional
            See `TSICL.impute` or `TSICL.forecast`.

        setting : Literal['imputation', 'forecasting']
            Whether the representation is computed from the imputation or the forecasting network.

        batch_size : int
            The batch size used for prediction.

        device : torch.device or str, optional
            Inference device; CUDA when available by default, CPU otherwise. `'mps'` (Apple GPU): experimental, in development.

        prediction_length : int
            Forecast horizon (forecasting only): the time grid then spans context + horizon, as in `forecast`.

        Returns
        -------
        all_latents : torch.Tensor or List[torch.Tensor]
            Tensor input: a tensor of shape `(batch, num_variates, num_latents, hidden_dim)`.
            List input: one tensor of shape `(num_variates, num_latents, hidden_dim)` per series.
            On CPU, in float32. With covariates, the tokens of the series only (the covariates' own tokens are
            dropped).
        """

        warn(
            "TSICL.extract_latent is deprecated and will be removed in a future release; use "
            "TSICL.extract_features for representations of time series",
            FutureWarning,
            stacklevel=2,
        )

        if setting not in ["imputation", "forecasting"]:
            raise ValueError(
                f"Arg setting should either be 'imputation' or 'forecasting', received '{setting}' instead"
            )

        device = self._get_device(device)
        
        self.forecaster.eval()
        self.imputer.eval()

        self.forecaster.to(device)
        self.imputer.to(device)
        
        # define grid length:
        grid_len = self._grid_len_imputation if setting == "imputation" else self._grid_len_forecasting

        self.this_context_length = self.max_context_length
        
        # 1/3 INPUT ADAPTER

        # prepare inputs:
        inputs, covars, num_var, num_batches, is_tensor, has_covar = self.input_adapter(
            inputs     = inputs,
            covars     = covars,
            batch_size = batch_size
        )
        # inputs is now a tensor (bs, t, 1) or a list of tensors (1, t, 1)

        # 2/3 RUN BATCH-WISE INFERENCE

        # allocate some space:
        all_latents = []

        # main loop:
        for idx in range(num_batches):

            # 
            series_c = inputs[idx*batch_size:(idx+1)*batch_size] if is_tensor else inputs[idx]
            assert isinstance(series_c, torch.Tensor)
            series_c = series_c.to(device)

            if covars is not None:
                covars_idx = covars[idx*batch_size:(idx+1)*batch_size] if is_tensor else covars[idx]
                assert isinstance(covars_idx, torch.Tensor)
                covars_idx = covars_idx.to(device)
            else:
                covars_idx = None

            # build context and target grids:
            grid = make_grid(grid_len, num_samples=len(series_c)).to(device)

            z_ = self._run_forward(
                grid               = grid,
                series_c           = series_c,
                covariates         = covars_idx,
                has_covar          = has_covar,
                prediction_length  = prediction_length,
                setting            = setting,
                denormalize        = False,
                save_scaler        = True,
                return_latent_only = True
            ) # (bs, 1 + num_covariates, num_latents, hidden_dim): each variate is its own series, covariates after it

            if z_.ndim == 4:
                z_ = z_[:, 0]   # tokens of the series itself: (bs, num_latents, hidden_dim)

            all_latents.append( z_.cpu().detach() )

        # 3/3 COLLECT FORECASTS

        # stack all preds:
        if isinstance(inputs, list):
            return all_latents
        else:
            all_latents  = torch.cat(all_latents, 0)
            all_latents  = rearrange(all_latents, "(b c) t d -> b c t d", c=num_var)

        return all_latents

    @torch.no_grad()
    def forecast(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | np.ndarray | None = None,
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        context_length: int | None = None,
        device: torch.device | str | None = None,
        denormalize: bool = True,
        point_estimator: Literal["mean", "median"] = "median",
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        squeeze_output: bool = True,
        tta: Literal["none", "lite", "all"] | None = "lite",
        clip_nonnegative: bool | None = None,
        integer_round: bool | None = None,
        sign_flip: bool | None = None,
        sort_quantiles: bool | None = None,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """
        Forecast future values for the given time series.

        Parameters
        ----------
        inputs
            The time series to forecast.
            May contain `NaN`s.
            Can be one of:

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(batch, context_length)`.
            If 3D, the array has shape `(batch, context_length, num_variates)` with `num_variates >= 1`.

            * A list of array-likes (`torch.Tensor` or `np.ndarray`), where each element is either 1D or 2D.
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(context_length, num_variates)`.
            *The `context_length`s may be different across elements of the list, not the `num_variates`*.
            
            * A list of dictionaries, where each dictionary may have the following keys.
                1. `target` (required): multi-dimensional array-likes (`torch.Tensor` or `np.ndarray`).
                If 1D, the array has shape `(context_length,)`.
                If 2D, the array has shape `(context_length, num_variates)`.
                Forecasts will be generated for items in `target`.
                2. `past_covariates` (optional): a dict of past-only covariates or past values of known future covariates.
                The keys of the dict
                must be names of the covariates and values must be 1-d `torch.Tensor` or `np.ndarray`
                with length equal to the `context_length` of `target`.
                3. `future_covariates` (optional): a dict of future values of known future covariates.
                The keys of the dict must be names of the
                covariates and values must be 1-d `torch.Tensor` or `np.ndarray` with length equal to the `prediction_length`.
                All keys in `future_covariates` must be a subset of the keys in `past_covariates`.

        covars (optional)
            The optional covariates available to help forecasting `inputs`.
            Each covariate has length `covar_length` where either
            `covar_length = context_length` (past-only) or
            `covar_length = context_length + prediction_length` (fully observed).
            Each covariate may contain `NaN` values observed at arbitrary timesteps.

            If `inputs` is a list of dicts with keys `past_covariates` or `future_covariates`, `covars` must be
            None (a ValueError otherwise).

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(covar_length,)`.
            If 2D, the array has shape `(batch, covar_length)`.
            If 3D, the array has shape `(batch, covar_length, num_variates)` with `num_variates >= 1`.

            * A list of array-likes (`torch.Tensor` or `np.ndarray`), where each element is either 1D or 2D.
            If 1D, the array has shape `(covar_length,)`.
            If 2D, the array has shape `(covar_length, num_variates)`.
            *The `covar_length`s may be different across elements of the list, not the `num_variates`*.

        prediction_length : int
            Number of timesteps to forecast (horizon).
        
        batch_size : int
            The batch size used for prediction.

        quantile_levels : List[float]
            Quantile levels to compute, by default [0.1, 0.2, ..., 0.9].
            Must be a subset of [0.01, 0.02, ..., 0.99].
        
        context_length : int, optional
            Maximum length used for the lookback window at inference.
            Defaults to the model maximum length, 4096.
        
        device : torch.device or str
            Set device for inference run. `'mps'` (Apple GPU): experimental, in development.
        
        denormalize : bool
            Whether to return z-normalized values (`False`) or denormalized values in data space (`True`).
        
        point_estimator : Literal['mean', 'median']:
            Set pointwise estimator as the 0.5 quantile (`'median'`, default) or as the `mean` of all quantiles.
        
        allow_auto_complete : bool
            Allow imputation of both the lookback window and/or the missing covariates, if any,
            and use the reconstructed values as extended context for the target time series.

        allow_covar_forecast : bool
            Allow forecasting of past-only covariates and use forecasted values as
            extended context for the target time series.
        
        squeeze_output : bool
            If `True` squeeze all unit dims in the outputs.

        tta : {'none', 'lite', 'all'}, optional
            Preset of model-free test-time adaptation (see `tsicl.utils.tta`), `'lite'` by default.
            `lite`: `sort_quantiles`, `clip_nonnegative` and `integer_round`, each applied only where it fits
            (clipping for series with a non-negative context, rounding for integer-valued ones), at negligible
            cost; `all`: `lite` and `sign_flip` (twice the compute); `none` (or `None`): raw model quantiles.
            Each option below, when given, overrides the preset.

        clip_nonnegative : bool, optional
            Quantiles clipped at 0 for the series whose observed context has no negative value.

        integer_round : bool, optional
            Quantiles rounded for the series whose observed context is integer-valued.

        sign_flip : bool, optional
            Forecast averaged with the mapped-back forecast of the negated series, its covariates negated too:
            `y_q = (F_q(x) - F_{1-q}(-x)) / 2`. Twice the compute.

        sort_quantiles : bool, optional
            Quantiles of every step sorted (the quantile head can cross them), before the sign-flip average.

        Returns
        -------
        mean : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing containing the pointwise forecasts.
            If Tensor, the output shape is `(batch, num_variates, prediction_length, 1)`, otherwise
            each element of the list has shape `(num_variates, prediction_length, 1)`.

        quantiles : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing quantile forecasts.
            If Tensor, the output shape is `(batch, num_variates, prediction_length, len(quantile_levels))`, otherwise
            each element of the list has shape `(num_variates, prediction_length, len(quantile_levels))`.
        """

        # EDF-Lab/ts-icl issue #17: bools, zeros and negative values used to fail late or pass silently
        prediction_length = _positive_int(prediction_length, "prediction_length")
        batch_size = _positive_int(batch_size, "batch_size")
        if context_length is not None:
            context_length = _positive_int(context_length, "context_length")

        check_dict_covariate_lengths(inputs, prediction_length)

        device = self._get_device(device)

        pred_fn = self._rollout_f

        if context_length is None:
            self.this_context_length = self.max_context_length
        else:
            self.this_context_length = min(self.max_context_length, context_length)

        clip_nonnegative, integer_round, sign_flip, sort_quantiles = resolve_tta(
            tta, clip_nonnegative, integer_round, sign_flip, sort_quantiles
        )

        if self.cov_repair and isinstance(inputs, list) and len(inputs) and isinstance(inputs[0], dict):
            return self._forecast_cov_repaired(
                inputs, prediction_length=prediction_length, batch_size=batch_size, quantile_levels=quantile_levels,
                context_length=context_length, device=device, denormalize=denormalize, point_estimator=point_estimator,
                allow_auto_complete=allow_auto_complete, allow_covar_forecast=allow_covar_forecast,
                squeeze_output=squeeze_output, clip_nonnegative=clip_nonnegative, integer_round=integer_round,
                sign_flip=sign_flip, sort_quantiles=sort_quantiles
            )
        
        mean, quantiles = self._predict_main(
            pred_fn              = pred_fn,
            inputs               = inputs,
            covars               = covars,
            grid_len             = self._grid_len_forecasting,
            prediction_length    = prediction_length,
            batch_size           = batch_size,
            quantile_levels      = quantile_levels,
            device               = device,
            denormalize          = denormalize,
            point_estimator      = point_estimator,
            allow_auto_complete  = allow_auto_complete,
            allow_covar_forecast = allow_covar_forecast,
            clip_nonnegative     = clip_nonnegative,
            integer_round        = integer_round,
            sign_flip            = sign_flip,
            sort_quantiles       = sort_quantiles,
        )
        if squeeze_output:
            mean      = mean.squeeze() if isinstance(mean, torch.Tensor) else [x.squeeze() for x in mean]
            quantiles = quantiles.squeeze() if isinstance(quantiles, torch.Tensor) else [x.squeeze() for x in quantiles]

        return mean, quantiles
    
    def _forecast_cov_repaired(
        self,
        inputs: List[dict],
        squeeze_output: bool,
        **kwargs
    ):
        """`forecast` of dict inputs with `cov_repair`: every item repaired, then forecast by groups of items
        that kept the same covariates (a batch needs one covariate set), the outputs back in input order."""

        span = self.cov_min_span if self.cov_min_span is not None else max(128, 4 * kwargs["prediction_length"])
        items = [repair_covariates(x, self.this_context_length, span) for x in inputs]

        key = lambda x: (tuple(x.get("past_covariates") or ()), tuple(x.get("future_covariates") or ()))
        groups: Dict[tuple, List[int]] = {}
        for i, x in enumerate(items):
            groups.setdefault(key(x), []).append(i)

        mean: List = [None] * len(items)
        quantiles: List = [None] * len(items)
        all_tensors = True
        self.cov_repair = False

        try:
            for (past, fut), idx in groups.items():
                sub = [items[i] if (past or fut) else items[i]["target"] for i in idx]   # no covariate left: plain series
                m, q = self.forecast(sub, squeeze_output=False, **kwargs)
                all_tensors &= isinstance(m, torch.Tensor)
                for j, i in enumerate(idx):
                    mean[i], quantiles[i] = m[j], q[j]
        finally:
            self.cov_repair = True

        if all_tensors and len({tuple(x.shape) for x in quantiles}) == 1:
            mean, quantiles = torch.stack(mean), torch.stack(quantiles) #type: ignore

        if squeeze_output:
            mean      = mean.squeeze() if isinstance(mean, torch.Tensor) else [x.squeeze() for x in mean] # type: ignore
            quantiles = quantiles.squeeze() if isinstance(quantiles, torch.Tensor) else [x.squeeze() for x in quantiles] # type: ignore

        return mean, quantiles

    @torch.no_grad()
    def impute(
        self,
        inputs,
        covars: List[torch.Tensor] | torch.Tensor | None = None,
        batch_size: int = 64,
        quantile_levels: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        device: torch.device | str | None = None,
        denormalize: bool = True,
        point_estimator: Literal["mean", "median"] = "median",
        allow_auto_complete: bool = False,
        replace_by_gt: bool = False,
        squeeze_output: bool = True,
        tta: Literal["none", "lite", "all"] | None = None,
        clip_nonnegative: bool | None = None,
        integer_round: bool | None = None,
        sign_flip: bool | None = None,
        sort_quantiles: bool | None = None,
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """
        Impute missing values in the given time series.

        Parameters
        ----------
        inputs
            The time series with missing values (`NaN`) to fill in.
            Can be one of:

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(batch, context_length)`.
            If 3D, the array has shape `(batch, context_length, num_variates)` with `num_variates >= 1`.

            * A list of array-likes (`torch.Tensor` or `np.ndarray`), where each element is either 1D or 2D.
            If 1D, the array has shape `(context_length,)`.
            If 2D, the array has shape `(context_length, num_variates)`.
            *The `context_length`s may be different across elements of the list, not the `num_variates`*.
            
            * A 2-dimensional `pd.DataFrame` of shape `(batch, context_length)`.

        covars : optional
            The optional covariates available to help imputing `inputs`.
            The covariates must be aligned on the same grid as  `inputs` (sequence length is `context_length`),
            but may contain missing values (`NaN`s) at arbitrary instants.
            Can be one of:

            * A multi-dimensional array-like (`torch.Tensor` or `np.ndarray`).
            If 1D, the array has shape `(context_length,)` (single covariate).
            If 2D, the array has shape `(batch, context_length)` (single covariate).
            If 3D, the array has shape `(batch, context_length, num_covariates)` with `num_covariates >= 1`.
            If 4D, the array has shape `(batch, num_covariates, context_length, 1)`.
            
            * A list of array-likes (`torch.Tensor` or `np.ndarray`). Each element mutli-dimensional.
            If 1D, the array has shape `(context_length,)` (single covariate).
            If 2D, the array has shape `(context_length, num_covariates)` with `num_covariates >= 1`.
            If 3D, the array has shape `(context_length, num_covariates, 1)`.

        batch_size : int
            The batch size used for prediction.

        quantile_levels : List[float]
            Quantile levels to compute, by default [0.1, 0.2, ..., 0.9].
            Must be a subset of [0.01, 0.02, ..., 0.99].

        device : torch.device or str
            Set device for inference run. `'mps'` (Apple GPU): experimental, in development.
        
        denormalize : bool
            Whether to return z-normalized values (`False`) or denormalized values in data space (`True`).
        
        point_estimator : Literal['mean', 'median']:
            Set pointwise estimator as the 0.5 quantile (`'median'`, default) or as the `mean` of all quantiles.
        
        allow_auto_complete : bool
            Allow imputation of the missing covariates, if any, and use the reconstructed covariates
            to impute the target time series.

        replace_by_gt : bool
            The method always reconstructs the whole time series, incl. the available observation.
            However, if this arg is set to `True`, reconstructed values are replaced by the ground truth,
            when available.
        
        squeeze_output : bool
            If `True` squeeze all unit dims in the outputs.

        tta : {'none', 'lite', 'all'}, optional
            Preset of model-free test-time adaptation, as in `forecast`, all off by default. `lite`: `sort_quantiles`,
            `clip_nonnegative` and `integer_round`; `all`: `lite` and `sign_flip`. Each option below, when given,
            overrides the preset.

        clip_nonnegative : bool, optional
            Quantiles clipped at 0 for the series whose observed values have no negative value.

        integer_round : bool, optional
            Quantiles rounded for the series whose observed values are integer-valued.

        sign_flip : bool, optional
            Reconstruction averaged with the mapped-back reconstruction of the negated series, its covariates negated
            too: `y_q = (F_q(x) - F_{1-q}(-x)) / 2`. Twice the compute.

        sort_quantiles : bool, optional
            Quantiles of every step sorted (the quantile head can cross them), before the sign-flip average.

        Returns
        -------
        mean : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing containing the pointwise reconstructions.
            If Tensor, the output shape is `(batch, num_variates, context_length, 1)`, otherwise
            each element of the list has shape `(num_variates, context_length, 1)`.

        quantiles : torch.Tensor or List[torch.Tensor]
            A batched torch Tensor or a list of torch Tensors containing quantile forecasts.
            If Tensor, the output shape is `(batch, num_variates, context_length, len(quantile_levels))`, otherwise
            each element of the list has shape `(num_variates, context_length, len(quantile_levels))`.
        """

        batch_size = _positive_int(batch_size, "batch_size")
        device = self._get_device(device)
    
        pred_fn = self._rollout_i

        clip_nonnegative, integer_round, sign_flip, sort_quantiles = resolve_tta(
            tta, clip_nonnegative, integer_round, sign_flip, sort_quantiles
        )

        mean, quantiles = self._predict_main(
            pred_fn             = pred_fn,
            inputs              = inputs,
            covars              = covars,
            grid_len            = self._grid_len_imputation,
            batch_size          = batch_size,
            quantile_levels     = quantile_levels,
            device              = device,
            denormalize         = denormalize,
            point_estimator     = point_estimator,
            allow_auto_complete = allow_auto_complete,
            replace_by_gt       = replace_by_gt,
            clip_nonnegative    = clip_nonnegative,
            integer_round       = integer_round,
            sign_flip           = sign_flip,
            sort_quantiles      = sort_quantiles,
        )

        if squeeze_output:
            mean      = mean.squeeze() if isinstance(mean, torch.Tensor) else [x.squeeze() for x in mean]
            quantiles = quantiles.squeeze() if isinstance(quantiles, torch.Tensor) else [x.squeeze() for x in quantiles]

        return mean, quantiles

    def extract_features(
        self,
        inputs,
        multivariate: Literal["cov", "ind"] = "cov",
        max_cov: int = 24,
        max_len: int | None = None,
        device: torch.device | str | None = None,
        source: Literal["imputer", "forecaster"] = "imputer",
    ):
        """
        Features of a collection of time series, read from the frozen imputer (or forecaster).

        Forward hooks pool the context tokens of the imputer at every depth into four blocks (see
        `tsicl.classification.features`): G (means at 4 depths), P (8 segment means at the same
        depths), A (share of positive values and max at all 13 depths), LAST (mean of the last
        depth). Linear detrending is off during the extraction, and the pipeline is left as it was.

        Parameters
        ----------
        inputs
            A `(n, T)` array or a list of 1-D series (univariate; lengths may differ, NaN allowed),
            or a `(n, C, T)` array (multivariate, equal lengths; NaN are interpolated).
        multivariate : {'cov', 'ind'}, default='cov'
            Multivariate series: each channel is read with the other channels as covariates (`cov`,
            at most `max_cov`, the most correlated ones *within `inputs`*), or alone (`ind`).
        max_cov : int, default=24
            Covariates per channel in `cov` mode.
        max_len : int, optional
            Longer series are average-pooled in time to at most `max_len` steps; by default the
            model's context limit, `max_context_length`.
        device : torch.device or str, optional
            Inference device; CUDA when available by default. `'mps'` (Apple GPU): experimental, in development.
        source : {'imputer', 'forecaster'}, default='imputer'
            The network read. `'forecaster'`: each series is forecast one step ahead (covariates past-only, no
            TTA) and the same blocks are pooled from the forecaster's context tokens.

        Returns
        -------
        features : tsicl.classification.FeatureBlocks
            `features.blocks[name]` is a `(n, C, d)` float32 array, `C = 1` for univariate series.
        """
        from .classification import TSICLFeatureExtractor

        extractor = TSICLFeatureExtractor(self, device=device, mode=multivariate, max_cov=max_cov, max_len=max_len,
                                          source=source)
        return extractor.fit_transform(inputs)

    def classify(
        self,
        train_inputs,
        train_labels,
        test_inputs,
        variant: Literal["auto", "combined", "last"] | List[str] = "auto",
        multivariate: Literal["cov", "ind"] = "cov",
        max_cov: int = 24,
        max_len: int | None = None,
        return_scores: bool = False,
        return_info: bool = False,
        device: torch.device | str | None = None,
        random_state: int = 0,
        cache_gb: float | None = 4.0,
        stream_above_gb: float | None = 8.0,
    ):
        """
        Classify time series with the frozen imputer, without training the network.

        The imputer's hidden states are pooled into feature blocks (`extract_features`), and a
        kernel ridge classifier is fitted on the labelled `train_inputs`, its regularization chosen
        by exact leave-one-out on them; `test_inputs` are never used for any choice.

        The features of each series are kept in a cache of the pipeline (`cache_gb`), keyed by what
        the model reads: later calls on the same series (other splits or resamples of a dataset,
        other variants) do not extract them again. Several variants in one call share one
        extraction. Multivariate collections whose features would not fit in memory
        (`stream_above_gb`) are read channel by channel instead, only the kernels being kept.

        Parameters
        ----------
        train_inputs, test_inputs
            A `(n, T)` array or a list of 1-D series (univariate; lengths may differ, NaN allowed),
            or a `(n, C, T)` array (multivariate, equal lengths; NaN are interpolated).
        train_labels : array-like of shape `(n_train,)`
            Labels of `train_inputs` (at least two classes).
        variant : {'auto', 'combined', 'last'} or a list of them, default='auto'
            `last`: mean token of the last layer; `combined`: kernel of the G, P and A blocks;
            `auto`: combined + MiniRocket features of the raw series (from `aeon`), or one of them
            alone when its leave-one-out accuracy is clearly higher. A list: the result of each
            variant, in a dict keyed by variant.
        multivariate : {'cov', 'ind'}, default='cov'
            See `extract_features`; the covariates of each channel are chosen on `train_inputs`.
        max_cov : int, default=24
            Covariates per channel in `cov` mode.
        max_len : int, optional
            Longer series are average-pooled in time to at most `max_len` steps; by default the
            model's context limit, `max_context_length`.
        return_scores : bool, default=False
            Also return the ridge scores, `(n_test, n_classes)`, columns in the order of the sorted
            classes.
        return_info : bool, default=False
            Also return a dict: `pick` (the kernel used, the choice of `auto`), `loo_accuracies`
            (`auto`), `cached` (share of the series whose features came from the cache), `streamed`
            and `cov_channels` (covariates of each channel, `cov` mode).
        device : torch.device or str, optional
            Inference device; CUDA when available by default. `'mps'` (Apple GPU): experimental, in development.
        random_state : int, default=0
            Seed of MiniRocket (`auto`).
        cache_gb : float or None, default=4.0
            Host memory of the feature cache (the oldest features are dropped beyond it); None or 0
            for no cache. `clear_feature_cache()` empties it.
        stream_above_gb : float or None, default=8.0
            Multivariate: above this estimate of the features' memory, kernels are built channel by
            channel (one channel's features in memory at a time, nothing cached); None: never.

        Returns
        -------
        labels : np.ndarray of shape `(n_test,)`
            Predicted labels; `(labels, scores)`, `(labels, info)` or `(labels, scores, info)` with
            `return_scores` / `return_info`. With a list of variants, a dict of these by variant.
        """
        from .classification import classify

        results = classify(
            self, train_inputs, train_labels, test_inputs,
            variant         = variant,
            multivariate    = multivariate,
            max_cov         = max_cov,
            max_len         = max_len,
            device          = device,
            random_state    = random_state,
            cache_gb        = cache_gb,
            stream_above_gb = stream_above_gb,
        )

        def pack(labels, scores, info):
            out = (labels,) + ((scores,) if return_scores else ()) + ((info,) if return_info else ())
            return out if len(out) > 1 else labels

        if isinstance(variant, str):
            return pack(*results[variant])
        return {v: pack(*r) for v, r in results.items()}

    def clear_feature_cache(self) -> None:
        """Empty the feature cache of `classify`."""
        if self._feature_cache is not None:
            self._feature_cache.clear()

    # ---------------
    # FORWARD PASS
    # ---------------

    def _predict_main(
        self,
        pred_fn: Callable,
        inputs,
        grid_len: int,
        covars: List[torch.Tensor] | torch.Tensor | np.ndarray | None = None,
        prediction_length: int = 0,
        batch_size: int = 64,
        quantile_levels: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        device: torch.device = torch.device("cuda"),
        denormalize: bool = False,
        point_estimator: Literal["mean", "median"] = "median",
        **kwargs
    ) -> Tuple[torch.Tensor | List[torch.Tensor], torch.Tensor | List[torch.Tensor]]:
        """
        Inference pass of TS-ICL.

        Parameters
        ----------
        inputs
            Available context values either has a tensor or a list of tensors.
        
        grid_len : int
            Max grid length for imputation or forecasting.

        covar
            The optional covariates available to help imputing `inputs`.
        
        prediction_length : int
            Queried horizon length (forecasting only).
        
        batch_size : int
            Max batch size to process the inputs.
        
        quantiles_levels : list[float]
            List of quantiles to fetch.
        
        device : torch.device or str
            Device to map the model to.
        
        denormalize : bool
            Whether the undo z-normalization after predicting.
        
        point_estimator : Literal['mean', 'median']:
            Set pointwise estimator as the 0.5 quantile (`'median'`, default) or as the `mean` of all quantiles.
            
        Returns
        -------
        point_forecast : torch.Tensor or List[torch.Tensor]
            Forecasts or imputed values as tensors of shape `(bs, num_variates, seq_len, 1)`.
        
        quantiles : torch.Tensor or List[torch.Tensor]
            Estimated quantiles as tensors of shape `(bs, num_variates, seq_len, num_quantiles)`.
        """

        if point_estimator not in ["mean", "median"]:
            raise ValueError(
                f"Point estimator should be `'mean'` or `'median'`, received `{point_estimator}` instead"
            )

        # 0/3 INITIALIZE PIPELINE

        self._device = device
        self.imputer.to(device)
        self.forecaster.to(device)

        # get quantile indices:
        quantile_indices = self._get_quantile_indices(quantile_levels)

        # EDF-Lab/ts-icl issue #25: the point forecast was computed from the requested levels only (the mean of
        # [0.6, 0.7, 0.8] is not a central forecast; a median without 0.5 fell back to that mean). It now comes
        # from the model's own levels, whatever `quantile_levels` returns: `median` = its 0.5 quantile, `mean` =
        # the mean of its 9 deciles 0.1 .. 0.9 (the former default output). 
        median_index = self._median_index()
        decile_indices = self._decile_indices()

        # get pointwise estimator fn:
        def _get_median(x: torch.Tensor) -> torch.Tensor:
            return x[..., median_index:(median_index+1)]

        def _get_mean(x: torch.Tensor) -> torch.Tensor:
            return x[..., decile_indices].mean(-1, keepdim = True)
        
        estimator = _get_median if point_estimator == "median" else _get_mean

        # 1/3 INPUT ADAPTER

        # prepare inputs:
        inputs, covars, num_var, num_batches, is_tensor, has_covar = self.input_adapter(
            inputs     = inputs,
            covars     = covars,
            batch_size = batch_size
        )
        # inputs is now a tensor (bs, t, 1) or a list of tensors (1, t, 1)
        # covars is now a tensor (bs, c, t, 1) or a list of tensors (1, c, t, 1) or None

        # 2/3 RUN BATCH-WISE INFERENCE

        def _predict_rows(series_rows: torch.Tensor, covar_rows: torch.Tensor | None) -> torch.Tensor:
            """`(b, t, Q + 1)` of a batch of series `(b, T, 1)`, covariates `(b, C, T_cov, 1)`: the requested
            quantiles, then the point forecast. Both are taken on the device from the head's levels (99), and only
            them are moved to the host: Q + 1 values per step instead of 99 (fm-impute kept 70 GB on the host for
            LoopSeattle5T in one call), and a transfer about 10x smaller."""
            series_rows = series_rows.to(device)
            covar_rows  = covar_rows.to(device) if covar_rows is not None else None
            grid = make_grid(grid_len, num_samples=len(series_rows)).to(device)
            yhat = pred_fn(
                grid              = grid,
                series_c          = series_rows,
                covariates        = covar_rows,
                has_covar         = has_covar,
                prediction_length = prediction_length,
                denormalize       = denormalize,
                **kwargs
            ) # tensor of shape (b, t, num_quantiles)
            yhat = torch.cat([yhat[..., quantile_indices], estimator(yhat)], dim=-1)
            return yhat.cpu().detach()

        is_forecast = pred_fn == self._rollout_f
        sign_flip = bool(kwargs.get("sign_flip", False))
        group_ragged = (
            self.group_ragged and is_forecast
            and not kwargs.get("allow_auto_complete", False) and not kwargs.get("allow_covar_forecast", False)
        )

        # Snapshot usable VRAM once after `.to(device)` so ragged groups share one driver query
        if self.token_budget == "auto" and torch.device(device).type == "cuda":
            self._call_vram_bytes = usable_cuda_memory(device)
        try:
            if group_ragged:
                if isinstance(inputs, torch.Tensor):
                    items = list(inputs.split(num_var))
                    covs = list(covars.split(num_var)) if isinstance(covars, torch.Tensor) else None
                else:
                    items, covs = inputs, covars
                quantiles = self._predict_ragged_grouped(
                    items, covs, prediction_length, batch_size, _predict_rows, sign_flip=sign_flip
                ) # type: ignore

            elif isinstance(inputs, torch.Tensor):
                # series of one length: batches of `batch_size` series, or of the token budget
                assert covars is None or isinstance(covars, torch.Tensor)
                # imputation with `replace_by_gt`: only the missing steps are queried (`_query_missing_index`)
                max_missing = None
                if not is_forecast and kwargs.get("replace_by_gt", False) and os.environ.get("TSICL_QUERY_MISSING", "1") != "0":
                    max_missing = int(torch.isnan(inputs).sum(dim=(1, 2)).max()) if len(inputs) else 0
                model_seq_len = self._forward_seq_len(
                    inputs.shape[1], is_forecast, prediction_length, has_covar, max_missing=max_missing)
                n_rows = 1 + (covars.shape[1] if covars is not None else 0)
                sign_mult = 2 if sign_flip else 1
                tokens = sign_mult * n_rows * model_seq_len
                quantiles = self._run_batches(
                    len(inputs), self._units_per_batch(tokens, batch_size, seq_len=model_seq_len), tokens,
                    lambda a, b: _predict_rows(inputs[a:b], covars[a:b] if covars is not None else None), # type: ignore
                    seq_len=model_seq_len,
                )

            else:
                # series of different lengths: one at a time (the variates of a series together)
                quantiles = []
                batch_covars = batchify(covars, batch_size=batch_size, device=device, batch_len=len(inputs))
                for series_ctx, covar_ctx in zip(inputs, batch_covars):
                    quantiles.append(_predict_rows(series_ctx, covar_ctx))
        finally:
            self._call_vram_bytes = None

        # 3/3 COLLECT FORECASTS

        # split the point forecast (last column, see `_predict_rows`) + stack all preds when possible:
        if isinstance(inputs, list):
            point_forecast = [x[..., -1:] for x in quantiles] # (c t 1)
            quantiles = [x[..., :-1] for x in quantiles]
        else:
            quantiles  = torch.cat(quantiles, 0)
            quantiles  = rearrange(quantiles, "(b c) t q -> b c t q", c=num_var)
            point_forecast = quantiles[..., -1:] # (b c t 1)
            quantiles  = quantiles[..., :-1]

        # check dims:
        if is_tensor:
            inputs = rearrange(inputs, "(b c) t 1 -> b c t 1", c=num_var)

        # safety check:
        assert len(quantiles) == len(inputs)
        
        return point_forecast, quantiles

    def _predict_ragged_grouped(
        self,
        inputs: List[torch.Tensor],
        covars: List[torch.Tensor] | None,
        prediction_length: int,
        batch_size: int,
        predict_rows: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
        sign_flip: bool = False,
    ) -> List[torch.Tensor]:
        """Forecasts of many series, batched, each one as if alone (`group_ragged=True`).

        Each series `(c, T, 1)` (its c variates) is cut to the last `context_length` steps, as the
        forecast does anyway (its covariates too: last steps of the past, plus the horizon if
        known), then its leading steps missing in every variate are dropped (alone they are
        dropped too: same points, same coordinates, rollouts included). Series are then grouped by
        context length, number of missing values of each variate and covariate shape: within a
        group, the context preparation pads no series (`prepare_context_tensors` pads to the
        fewest missing values of the batch) and the NaN completion is seeded per series, so a
        series gets the same forecast as alone. Groups are batched at variate granularity whenever
        variates are independent (`nan_fill="duplicates"` or uniform per-variate NaN counts) so
        `token_budget` and OOM halving can split single high-variate series. Returns the
        quantiles `(c, H, Q)` of every series, in input order.
        """
        H, ctx = prediction_length, self.this_context_length
        keys, cut = [], []
        for i, x in enumerate(inputs):
            T = x.shape[1]
            L = min(T, ctx)
            cov = covars[i] if covars is not None else None
            if cov is not None:
                T_cov = cov.shape[-2]
                if T_cov == T + H:
                    cov = cov[..., -(L + H):, :]
                elif T_cov == T:
                    cov = cov[..., -L:, :]
                else:
                    # not a valid covariate length: alone, untouched (the forecast reports it)
                    keys.append(("alone", i))
                    cut.append((x, covars[i])) # type: ignore
                    continue
            x = x[:, -L:]
            # leading steps missing in every variate (series starting late in a panel)
            observed = ~torch.isnan(x).all(dim=0).reshape(-1)
            lead = int(observed.float().argmax()) if observed.any() else 0
            if lead:
                x = x[:, lead:]
                cov = cov[..., lead:, :] if cov is not None else None
            # NaN counts set the context length only when the NaNs are dropped
            nans = () if self.nan_fill == "duplicates" else tuple(int(n) for n in torch.isnan(x).sum(dim=(1, 2)))
            keys.append((x.shape[1], nans, None if cov is None else tuple(cov.shape[1:])))
            cut.append((x, cov))

        out: List[torch.Tensor | None] = [None] * len(inputs)
        order = sorted(range(len(inputs)), key=lambda i: str(keys[i]))
        start = 0
        while start < len(order):
            stop = start
            while stop < len(order) and keys[order[stop]] == keys[order[start]]:
                stop += 1
            group = order[start:stop]
            start = stop

            x_g = torch.cat([cut[i][0] for i in group])                                  # (n c, L, 1)
            c_g = torch.cat([cut[i][1] for i in group]) if cut[group[0]][1] is not None else None
            c = cut[group[0]][0].shape[0]                                               # variates per series
            key0 = keys[group[0]]
            # Batch at variate granularity so token_budget / OOM halving can split high-variate
            # series (e.g. 1 series with 50-100 variates); keep whole-series batches only when
            # `nan_fill="batch"` mixes differing per-variate NaN counts or for malformed inputs.
            split_variates = key0[0] != "alone" and (self.nan_fill == "duplicates" or len(set(key0[1])) <= 1)
            model_seq_len = self._forward_seq_len(x_g.shape[1], True, H, c_g is not None)
            sign_mult = 2 if sign_flip else 1
            if split_variates:
                tokens = sign_mult * (1 + (c_g.shape[1] if c_g is not None else 0)) * model_seq_len
                per_batch = self._units_per_batch(tokens, batch_size, seq_len=model_seq_len)
                parts = self._run_batches(
                    len(x_g), per_batch, tokens,
                    lambda a, b: predict_rows(x_g[a:b], c_g[a:b] if c_g is not None else None),
                    seq_len=model_seq_len,
                )
            else:
                tokens = sign_mult * c * (1 + (c_g.shape[1] if c_g is not None else 0)) * model_seq_len
                per_batch = self._units_per_batch(tokens, max(1, batch_size // c), seq_len=model_seq_len)
                parts = self._run_batches(
                    len(group), per_batch, tokens,
                    lambda a, b: predict_rows(x_g[a * c:b * c], c_g[a * c:b * c] if c_g is not None else None),
                    seq_len=model_seq_len,
                )
            q = torch.cat(parts)                                                        # (n c, H, Q)
            for j, i in enumerate(group):
                out[i] = q[j * c:(j + 1) * c]

        assert all(q is not None for q in out)
        return out  # type: ignore[return-value]
    
    def _rollout_f(
        self,
        grid: torch.Tensor,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        has_covar: bool,
        prediction_length: int,
        denormalize: bool,
        allow_auto_complete: bool = False,
        allow_covar_forecast: bool = False,
        clip_nonnegative: bool = False,
        integer_round: bool = False,
        sign_flip: bool = False,
        sort_quantiles: bool = False
    ) -> torch.Tensor:
        """Forecasting wrapper.

        Returns
        -------
        yhat : torch.Tensor
            Estimated quantiles of shape `(bs, prediction_length, Q)`
        """
        
        if prediction_length > self.max_target_length:
            
            # series_c (bs, T, 1)
            # covariates (bs, C, T_cov, 1)

            n_rollouts = prediction_length // self.max_target_length + int(prediction_length % self.max_target_length > 0)
            yhat = []

            covar_on_future = False
            covariates_ii = None
            if isinstance(covariates, torch.Tensor):

                covar_len = covariates.shape[-2]
                # determine whether the covariates are past-only or fully-observed:

                covar_on_future = covar_len > series_c.shape[-2]
                # safety check:
                if covar_on_future:
                    assert covar_len == prediction_length + series_c.shape[-2]
                
                covar_past    = covariates[...,:series_c.shape[-2],:]
                covar_horizon = covariates[...,series_c.shape[-2]:,:] if covar_on_future else \
                    torch.nan * torch.ones(*covariates.shape[:-2], prediction_length, 1).to(covariates.device)
                
                covariates_ii = covariates[...,:series_c.shape[-2]+self.max_target_length,:] if covar_on_future else covariates

            # clip / round flags of the first step, reused by the next ones (see `_predict_batch`)
            tta_flags: dict = {}

            for ii in range(n_rollouts):

                # EDF-Lab/ts-icl PR #1: the covariate window of a step was concatenated along the batch axis (crash),
                # sliced at `ii * pred_len` (wrong offset on a shorter last step) and the last step was empty when
                # the horizon is a multiple of the maximum one. Steps start at ii * max_target_length.
                start = ii * self.max_target_length
                pred_len = min(self.max_target_length, prediction_length - start)

                # update covariates:
                if isinstance(covariates, torch.Tensor):
                    covariates_ii = torch.cat([
                        covar_past,
                        covar_horizon[...,start:start+pred_len,:]
                    ], dim=-2) if covar_on_future else covar_past

                yhat_ii = self._run_forward(
                    grid                 = grid,
                    series_c             = series_c,
                    covariates           = covariates_ii,
                    has_covar            = has_covar,
                    prediction_length    = pred_len,
                    setting              = "forecasting",
                    denormalize          = True,
                    save_scaler          = (ii==0),
                    allow_auto_complete  = allow_auto_complete,
                    allow_covar_forecast = allow_covar_forecast,
                    clip_nonnegative     = clip_nonnegative,
                    integer_round        = integer_round,
                    sign_flip            = sign_flip,
                    sort_quantiles       = sort_quantiles,
                    tta_flags            = tta_flags,
                )

                yhat.append(yhat_ii)

                # update context:
                series_c = torch.cat([
                    series_c,                          # (bs, t_in, 1)
                    yhat_ii.mean(dim=-1, keepdim=True) # (bs, t_mis, 1)
                ], dim = 1)

                # update covariates:
                if isinstance(covariates_ii, torch.Tensor):
                    covar_past = torch.cat([
                        covar_past,
                        covar_horizon[...,start:start+pred_len,:]
                    ], dim = -2)

            
            # stack forecasts: 
            yhat = torch.cat(yhat, dim=1) # (bs, t, q)
            if not denormalize:
                yhat = self.scaler.transform(yhat)

        else:

            yhat = self._run_forward(
                grid                 = grid,
                series_c             = series_c,
                covariates           = covariates,
                has_covar            = has_covar,
                prediction_length    = prediction_length,
                setting              = "forecasting",
                denormalize          = denormalize,
                save_scaler          = not denormalize,
                allow_auto_complete  = allow_auto_complete,
                allow_covar_forecast = allow_covar_forecast,
                clip_nonnegative     = clip_nonnegative,
                integer_round        = integer_round,
                sign_flip            = sign_flip,
                sort_quantiles       = sort_quantiles,
            )
            
        return yhat

    def _rollout_i(
        self,
        grid: torch.Tensor,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        has_covar: bool,
        denormalize: bool,
        prediction_length: int = 0,
        allow_auto_complete: bool = False,
        replace_by_gt: bool = False,
        **kwargs
    ) -> torch.Tensor:
        """Imputation wrapper (`kwargs`: the test-time adaptation options of `_predict_batch`).

        Returns
        -------
        yhat : torch.Tensor
            Estimated quantiles of shape `(bs, seq_len, Q)`
        """
        
        context_length = series_c.shape[1]

        if context_length > self.max_context_length:
            
            raise NotImplementedError(
                f"Imputation supports context windows of maximum length {self.max_context_length}, \
                cannot handle series of len {context_length}. \
                Rollout will be implemented in a future version."
            )

            # n_rollouts = context_length // self.max_context_length + int(context_length % self.max_context_length > 0)
            # yhat = []

        else:

            yhat = self._run_forward(
                grid                = grid,
                series_c            = series_c,
                covariates          = covariates,
                has_covar           = has_covar,
                prediction_length   = prediction_length,
                setting             = "imputation",
                denormalize         = denormalize,
                save_scaler         = not denormalize,
                allow_auto_complete = allow_auto_complete,
                replace_by_gt       = replace_by_gt,
                **kwargs
            )
            
        return yhat
            
    def _run_forward(
        self,
        grid: torch.Tensor,
        series_c: torch.Tensor,
        covariates: torch.Tensor | None,
        has_covar: bool,
        prediction_length: int | None,
        setting: Literal["imputation", "forecasting"],
        denormalize: bool,
        save_scaler: bool,
        return_latent_only: bool = False,
        **kwargs
    ) -> torch.Tensor:
        """Create batch tensors and run TS-ICL forward pass.

        Parameters
        ----------
        grid : torch.Tensor
            Raw time coordinates, tensor of shape `(batch, max_grid_len, 1)`.

        series_c : torch.Tensor
            Preprocessed context series, of shape `(batch, seq_len, 1)`.

        covariates : torch.Tensor, optional
            Preprocessed covariates, if any, of shape `(batch, num_covariates, covar_seq_len, 1)`.

        has_covar : bool
            Whether `covariates` is not None.
        
        prediction_length : int
            Number of timesteps to forecast (forecasting-only).
        
        setting : Literal['imputation', 'forecasting']
            Task setting, imputation or forecasting.
        
        denormalize : bool
            Whether the undo z-normalization after predicting.
        
        save_scaler : bool
            Whether to save z-normalization stats.
        
        return_latent_only: bool
            If True, return latent representations instead of predicted quantiles.

        Returns
        -------
        yhat : torch.Tensor
            Predicted target quantiles of shape `(bs, T_mis, Q)` or
            latent representation of shape `(bs, num_variates, num_latents, hidden_dim)`.
        """
        
        if setting not in ["imputation", "forecasting"]:
            raise ValueError(
                f"Arg setting should either be 'imputation' or 'forecasting', received '{setting}' instead"
            )

        # check preprocessing went OK:
        assert grid.ndim == 3        
        assert series_c.ndim == 3
        assert series_c.shape[-1] == 1
        
        # prepare tensors:
        if setting == "forecasting":
            if ( not isinstance(prediction_length, int) ) or prediction_length <= 0:
                raise ValueError(
                    f"Arg `prediction_length` should be a >0 `int`, received {prediction_length} instead"
                )
            processed_inputs = self._get_context_target_coords_f(
                grid = grid, series_c = series_c, horizon_len = prediction_length, covariates = covariates, **kwargs
            )
        else:
            processed_inputs = self._get_context_target_coords_i(
                grid = grid, series_c = series_c, covariates = covariates, query_missing = not return_latent_only,
                **kwargs
            )

        # predict:
        yhat = self._predict_batch(
            series_c           = processed_inputs["series_c"], # (bs, max_context_len, 1)
            coords_c           = processed_inputs["coords_c"], # (bs, max_context_len, 1)
            coords_t           = processed_inputs["coords_t"], # (bs, query_seq_len, 1)
            covar_c            = processed_inputs["covar_c"] if has_covar else None,
            covar_t            = processed_inputs.get("covar_t") if has_covar else None,
            query_index        = processed_inputs.get("query_index"),  # imputation of the missing steps only
            grid_full          = processed_inputs.get("grid_full"),
            covar_full         = processed_inputs.get("covar_full") if has_covar else None,
            setting            = setting,
            denormalize        = denormalize,
            save_scaler        = save_scaler,
            return_latent_only = return_latent_only,
            **kwargs
        )

        return yhat

    def _predict_batch(
        self,
        series_c: torch.Tensor,
        coords_c: torch.Tensor,
        coords_t: torch.Tensor,
        covar_c: torch.Tensor | None = None,
        covar_t: torch.Tensor | None = None,
        setting: Literal["imputation", "forecasting"] = "imputation",
        denormalize: bool = False,
        save_scaler: bool = False,
        return_latent_only: bool = False,
        clip_nonnegative: bool = False,
        integer_round: bool = False,
        sign_flip: bool = False,
        sort_quantiles: bool = False,
        query_index: torch.Tensor | None = None,
        grid_full: torch.Tensor | None = None,
        covar_full: torch.Tensor | None = None,
        **kwargs
    ) -> torch.Tensor:
        """Run one forward of TS-ICL on batched data.

        Parameters
        ----------
        series_c : torch.Tensor
            `(bs, T_ctx, 1)` tensor of observed values.

        coords_c : torch.Tensor
            `(bs, T_ctx, 1)` tensor of observed coords.

        coords_t : torch.Tensor
            `(bs, T_mis, 1)` tensor of queried coords.

        covar_c : torch.Tensor, optional
            `(bs, C, T_ctx, 1)` tensor of covariates on context grid.

        covar_t : torch.Tensor, optional
            `(bs, C, T_mis, 1)` tensor of covariates on target grid.

        setting : Literal['imputation', 'forecasting']
            Task setting, imputation or forecasting.
        
        denormalize : bool
            Whether the undo z-normalization after predicting.
        
        save_scaler : bool
            Whether to save z-normalization stats.
        
        return_latent_only: bool
            If True, return latent representations instead of predicted quantiles.

        query_index, grid_full, covar_full : torch.Tensor, optional
            Imputation with `replace_by_gt=True` (`_query_missing_index`): `coords_t` and `covar_t` hold only the
            queried steps `query_index` `(bs, n_q)` of the whole grid `grid_full` `(bs, T, 1)` (covariates on it:
            `covar_full`). The covariates are normalized as on the whole grid, and the outputs are returned on the
            whole grid, the observed steps replaced by their values: the same output as querying every step.

        Returns
        -------
        out : torch.Tensor
            Predicted target quantiles of shape `(bs, T_mis, Q)` or
            latent representation of shape `(bs, num_variates, num_latents, hidden_dim)`.
        """

        # select model, imputer or forecaster:
        model = self.imputer if setting == "imputation" else self.forecaster
        grid_len = self._grid_len_imputation if setting == "imputation" else self._grid_len_forecasting

        series_covar = None

        # replace nans:
        if setting == "forecasting":
            out = complete_nans(series_c, coords_c, is_test=True)
            series_c, coords_c = out["values"], out["coords"]

        min_std = CONSTANT_STD_TOL if self.constant_std_to_one else None

        if sign_flip:
            series_c = torch.cat([series_c, -series_c])
            coords_c = torch.cat([coords_c, coords_c])
            coords_t = torch.cat([coords_t, coords_t])
            if query_index is not None:
                query_index = torch.cat([query_index, query_index])
                grid_full = torch.cat([grid_full, grid_full])                                   # type: ignore

        # optional linear detrending (TimesFM-3), fitted on the context:
        detrender = None
        series_c_in = series_c
        if self.detrend_threshold is not None:
            detrender = LinearDetrender(threshold=self.detrend_threshold)
            detrender.fit(series_c, coords_c)
            series_c_in = detrender.transform(series_c, coords_c)

        # z-normalize context series:
        scaler   = CustomStandardScaler(dim=1,epsilon=1e-5, min_std=min_std)
        scaler.fit(series_c_in)
        series_c_norm = scaler.transform(series_c_in)

        # the scaler exposed to the caller (`self.scaler`, `denormalize=False`) keeps the
        # meaning it has without detrending: z-normalization stats of the raw context.
        out_scaler = scaler
        if detrender is not None:
            out_scaler = CustomStandardScaler(dim=1,epsilon=1e-5,min_std=min_std)
            out_scaler.fit(series_c)

        # z-normalize covariate series:
        coords_covar = query_coords_for_covar = None
        series_covar_head = coords_covar_enc = None
        if (covar_c is not None) and (covar_t is not None):
            series_covar = znorm_nan(torch.cat([covar_c, covar_t], dim=-2), min_std) # (bs, C, max_context_len + query_seq_len, 1)
            if covar_full is not None:
                # only the missing steps queried: the encoder reads the covariates on the whole grid, normalized on it
                # (what it reads when every step is queried), the ICL head reads them on the queried steps only
                full = torch.cat([covar_c, covar_full], dim=-2)
                series_covar_head = znorm_nan(torch.cat([covar_c, covar_t], dim=-2), min_std, ref=full)
                series_covar = znorm_nan(full, min_std)
                coords_covar_enc = torch.cat([coords_c[: len(covar_c)], grid_full[: len(covar_c)]], dim=1)  # type: ignore
        elif (covar_c is not None) and self._cov_rows:
            # past-only covariates: observed on the context only
            series_covar = znorm_nan(covar_c, min_std)
            query_coords_for_covar = coords_c

        # if (covar_c is not None) and (covar_t is not None):
        #     # series_covar = znorm_nan(torch.cat([covar_c, covar_t], dim=-2), min_std=min_std)
        #     scaler_cov = CustomStandardScaler(dim=-2,epsilon=1e-7, min_std=min_std)
        #     scaler_cov.fit(torch.cat([covar_c, covar_t], dim=-2)) # type: ignore
        #     series_covar = scaler_cov.transform(torch.cat([covar_c, covar_t], dim=-2)) # (bs, C, max_context_len + query_seq_len, 1)

            # scaler_cov = CustomStandardScaler(dim=-2,epsilon=1e-7, min_std=min_std)
            # scaler_cov.fit(covar_t) # type: ignore
            # covar_t      = scaler_cov.transform(covar_t)         # (bs, C, query_seq_len, 1)
            # covar_c      = scaler_cov.transform(covar_c)         # (bs, C, max_context_len, 1)
            # series_covar = torch.cat([covar_c, covar_t], dim=-2) # (bs, C, max_context_len + query_seq_len, 1)

        # second half of the sign flip: the covariates negated with the target, as `tsicl.utils.tta` does (the
        # z-normalization is odd: negating the normalized covariates is normalizing the negated ones). Both branches:
        # with future covariates the second half was missing (batch mismatch).
        if sign_flip and series_covar is not None:
            series_covar = torch.cat([series_covar, -series_covar])
            if series_covar_head is not None:
                series_covar_head = torch.cat([series_covar_head, -series_covar_head])
                coords_covar_enc = torch.cat([coords_covar_enc, coords_covar_enc])               # type: ignore

        # build query coords:
        query_coords = torch.cat([coords_c, coords_t], dim=1) # [N, T_in+T, 1]

        # get predictions:
        dtype = self.inference_dtype
        out = self._call_model(
            model,
            series               = series_c_norm.to(dtype),
            coords               = coords_c,
            target_coords        = query_coords,
            series_covar         = series_covar.to(dtype) if series_covar is not None else None,
            coords_covar         = coords_covar_enc if coords_covar_enc is not None else (
                                       query_coords if query_coords_for_covar is None else query_coords_for_covar),
            undo_asinh_transform = True,
            return_latent_only   = return_latent_only,
            grid_len             = grid_len,
            **({"series_covar_head": series_covar_head.to(dtype)} if series_covar_head is not None else {})
        )
        if return_latent_only:
            return out.float()
        else:
            quantiles, _ = out

        if save_scaler:
            self.scaler = out_scaler

        if query_index is not None:
            # back on the whole grid: the queried steps where they belong; the observed steps are set to their values by
            # `replace_by_gt` below (every step not queried is observed)
            full = quantiles.new_zeros((quantiles.shape[0], grid_full.shape[1], quantiles.shape[-1]))  # type: ignore
            quantiles = full.scatter(1, query_index[..., None].expand(-1, -1, quantiles.shape[-1]), quantiles)
            coords_t = grid_full                                                                # type: ignore

        if sort_quantiles:
            quantiles = quantiles.sort(dim=-1).values

        # by default, available context is replaced by predited reconstructions
        # here, we allow forcing available context to be set to ground truth
        # in the predicted quantiles:
        # (arg used in imputation only)
        if kwargs.get("replace_by_gt", False):
            
            # if coords_t[i,j]==coords_c[i,k]
            # then we set quantiles[i,j,:] = series_c​[i,k,0]:

            # build match matrix of shape (bs, query_seq_len, max_seq_len):
            match = (coords_t == coords_c.transpose(1, 2))            

            # get non_zero indices:
            b_idx, t1_idx, t2_idx = match.nonzero(as_tuple=True)

            # replace values + repeat on all quantiles:
            quantiles[b_idx, t1_idx] = repeat(series_c_norm[b_idx, t2_idx], "n 1 -> n q", q=quantiles.shape[-1])

        if detrender is not None:
            # back to the raw scale, trend added back, then to the space the caller asked for:
            quantiles = detrender.inv_transform(scaler.inv_transform(quantiles), coords_t)
            if not denormalize:
                quantiles = out_scaler.transform(quantiles)

        elif denormalize:
            quantiles = scaler.inv_transform(quantiles)
            # if std_mask.sum() > 0:
            #     quantiles[std_mask] = repeat(series_c[std_mask].mean(dim=1,keepdim=True), "b 1 q -> b h q", h = quantiles.shape[1])

        if sign_flip:
            positive, negative = quantiles.chunk(2) # b t q
            quantiles = (positive - negative.flip(2)) / 2

        if not denormalize:
            return quantiles
        else:
            # which series are non-negative / integer-valued, from the context the model reads. A forecast rollout
            # passes the same `tta_flags` dict to every step: the flags of its first step are kept, since the later
            # contexts end with the mean of the rounded quantiles, which is rarely an integer (rounding would stop
            # after the first step).
            tta_flags = kwargs.get("tta_flags")
            if (clip_nonnegative or integer_round) and not tta_flags:
                bs = len(series_c) // 2 if sign_flip else len(series_c)
                observed = torch.isfinite(series_c[:bs]) # b t 1
                flags = {
                    "nonnegative": observed.any(dim=-2) & ~(observed & (series_c[:bs] < 0)).any(dim=-2), # b 1
                    "integers": observed.any(dim=-2) & ~(observed & (series_c[:bs] != series_c[:bs].round())).any(dim=-2),
                }
                if tta_flags is not None:
                    tta_flags.update(flags)
                tta_flags = flags

            if clip_nonnegative:
                quantiles = torch.where(tta_flags["nonnegative"][..., None], quantiles.clamp_min(0), quantiles) # type: ignore[index]

            if integer_round:
                quantiles = torch.where(tta_flags["integers"][..., None], quantiles.round(), quantiles) # type: ignore[index]

        return quantiles


def _positive_int(value, name: str) -> int:
    """`value` as an int (numpy integers accepted), or a ValueError when it is not a positive integer (a bool neither)."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"arg `{name}` should be a positive int, received {value!r} instead")
    return int(value)
