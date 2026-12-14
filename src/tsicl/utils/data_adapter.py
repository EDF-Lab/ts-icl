from numbers import Integral
from typing import Tuple
from warnings import warn

import numpy as np
import pandas as pd
import torch
from einops import rearrange


def _to_float32_tensor(x, name: str = "inputs") -> torch.Tensor:
    """Convert a supported array-like (`torch.Tensor`, `np.ndarray`, `pd.DataFrame`) to a finite-or-NaN
    `float32` tensor while rejecting empty axes and `±inf` values (EDF-Lab/ts-icl issue #17, @lenzone91).
    """
    if isinstance(x, torch.Tensor):
        if not (torch.is_floating_point(x) or x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
            raise ValueError(f"`{name}` tensor has unsupported dtype {x.dtype}")
        t = x.to(dtype=torch.float32)
    elif isinstance(x, pd.DataFrame):
        try:
            arr = np.asarray(x.values, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"`{name}` DataFrame contains non-numeric values") from exc
        t = torch.as_tensor(arr, dtype=torch.float32)
    elif isinstance(x, np.ndarray):
        if x.dtype == object or not (np.issubdtype(x.dtype, np.floating) or np.issubdtype(x.dtype, np.integer)):
            raise ValueError(f"`{name}` NumPy array has unsupported dtype {x.dtype}")
        t = torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=torch.float32)
    else:
        raise ValueError(
            f"`{name}` type {type(x)} not supported, should be one of `torch.Tensor`, `np.ndarray`, `pd.DataFrame` or a `list`"
        )

    if 0 in t.shape:
        raise ValueError(f"`{name}` must not have empty dimensions, got shape {tuple(t.shape)}")
    if torch.isinf(t).any():
        raise ValueError(f"`{name}` contains infinite values; encode missing observations as NaN")
    return t


def _to_1d_dict_covariate(v, sample_idx: int, kind: str, key: str) -> torch.Tensor:
    """Convert a dictionary covariate value to a 1-D float32 tensor without collapsing length-1 `(1,)`
    arrays to scalars (EDF-Lab/ts-icl issue #17, @lenzone91).
    """
    t = _to_float32_tensor(v, name=f"sample {sample_idx} {kind}['{key}']")
    if t.ndim == 1:
        return t
    if t.ndim == 2 and 1 in t.shape:
        return t.reshape(-1)
    raise ValueError(
        f"sample {sample_idx}: {kind}['{key}'] must be a 1D array or tensor, got shape {tuple(t.shape)}"
    )


def validate_target_inputs(
    inputs: list | torch.Tensor | np.ndarray | pd.DataFrame,
    batch_size: int
) -> Tuple[int, bool, int, list | torch.Tensor]:
    """Check dims and standardize all target tensor shapes.

    Ignore covariates.

    Returns
    -------
    num_batches : int
        The total number of mini batches to process.
    
    is_tensor : bool
        Whether the returned inputs are torch Tensor.
    
    num_var : int
        Number of target variables now hidden in batch dimension.
    
    out : torch.Tensor or list
        Preprocessed inputs as Tensors of shape `(batch, seq_len, 1)`.
        If multiple variables to predict, all are stacked in the batch dimension.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
        raise ValueError(f"`batch_size` must be a positive integer, received {batch_size!r}")

    # convert list of tensors to stacked tensor, whenever possible:
    if isinstance(inputs, list):
        if len(inputs) == 0:
            raise ValueError("`inputs` is an empty list: give at least one series")

        # for fevbench
        if isinstance(inputs[0], dict):
            if not all(isinstance(d, dict) for d in inputs):
                raise ValueError("All elements of a dictionary `inputs` list must be dicts")
            missing_target = [i for i, d in enumerate(inputs) if "target" not in d]
            if missing_target:
                i0 = missing_target[0]
                raise ValueError(
                    f"Dict input at index {i0} should have a 'target' key, received keys {list(inputs[i0].keys())} instead"
                )
            out, _ = _list_dict_inputs_utils(inputs, key="target", _future_cov_keys=[])  # Tensor or list[Tensor]
        else:
            out = [_to_float32_tensor(x, name=f"inputs[{i}]") for i, x in enumerate(inputs)]

        # for time
        if isinstance(out, list) and isinstance(out[0], torch.Tensor):
            if all(val.shape == out[0].shape for val in out):
                out = torch.stack(out, dim=0)  # (bs, t, c)

    else:
        out = _to_float32_tensor(inputs, name="inputs")

    # case 1: batched tensor:
    is_tensor = True
    if isinstance(out, torch.Tensor):
        # make sure the Tensor has shape (b, t, 1):
        # (b possibly includes the channel dim)
        out, num_var = _check_input_dim(out, has_batch_dim=True)  # (bs, t, 1)
        num_batches = len(out) // batch_size + (len(out) % batch_size > 0)

    # case 2: list of 1D/2D tensors (irregular lengths):
    elif isinstance(out, list):
        checked = [_check_input_dim(x, has_batch_dim=False) for x in out]  # [((c, t, 1), c), ...]
        variate_counts = [c for _, c in checked]
        # EDF-Lab/ts-icl issue #16 (reported by @lenzone91): enforce uniform `num_variates` across list elements.
        if len(set(variate_counts)) > 1:
            raise ValueError(
                f"All elements in `inputs` list must have the same number of variates, got {variate_counts}"
            )
        num_var = variate_counts[0]
        out = [x for x, _ in checked]

        num_batches = len(out)
        is_tensor = False

    else:
        raise NotImplementedError

    return num_batches, is_tensor, num_var, out


def _check_input_dim(
    x: torch.Tensor,
    has_batch_dim: bool = True
) -> Tuple[torch.Tensor, int]:
    """Convert arbitrary tensors of C channels and T timesteps into 3D univariate tensors.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor to check
    has_batch_dim : bool
        Whether `x` has a first batch dimension
    
    Returns
    -------
    x : torch.Tensor
        3D Tensor of shape `(bs x C, T, 1)` (variable dim in the batch dim)
    
    num_var : int
        number of channels (now hidden in batch dim)

    Raises
    ------
    ValueError
        If a one of the samples has no observation (full of NaNs)
    """
    if x.ndim == 0:
        raise ValueError("Scalar 0D inputs are not supported; pass at least a 1D series")
    if x.ndim == 1:
        x = x.unsqueeze(0).unsqueeze(-1)  # (1, t, 1)
    elif x.ndim == 2:
        dim = -1 if has_batch_dim else 0
        x = x.unsqueeze(dim)  # (b, t, 1)

    if x.ndim != 3:
        raise ValueError(f"Expected 1D, 2D, or 3D target tensor, got shape {tuple(x.shape)}")

    # channel independence --> channel in batch dim:
    num_var = x.shape[-1]
    if num_var > 1:
        x = rearrange(x, "b t c -> (b c) t 1")

    # raise error if a sample contains only NaNs:
    if ((~x.isnan()).sum(1) == 0).sum(0) > 0:
        raise ValueError(
            f"Input tensor of shape {x.shape} contains at least one sample full of NaNs, stop here"
        )

    return x, num_var


def _list_dict_inputs_utils(
    list_inputs: list[dict],
    key: str,
    _future_cov_keys: list
) -> Tuple[torch.Tensor | list | None, list]:

    first_input = list_inputs[0]
    if not all(isinstance(d, dict) and key in d for d in list_inputs):
        raise ValueError(f"Expected every dictionary sample to define key '{key}'")

    # handle 'target':
    if isinstance(first_input[key], (torch.Tensor, np.ndarray, pd.DataFrame)):
        converted = [_to_float32_tensor(d[key], name=f"inputs[{i}]['{key}']") for i, d in enumerate(list_inputs)]
        if all(t.shape == converted[0].shape for t in converted):
            out = torch.stack(converted)  # (bs, ...)
        else:
            out = converted

    # handle 'past_covariates' and 'future_covariates'
    else:
        if not all(isinstance(d[key], dict) for d in list_inputs):
            raise ValueError(f"Expected `{key}` in each sample to be a dictionary")

        list_keys = list(first_input[key].keys())

        if len(list_keys) == 0:
            if any(len(d[key]) > 0 for d in list_inputs):
                raise ValueError(f"Expected all samples in `{key}` dicts to have identical covariate keys.")
            return None, _future_cov_keys

        if len(_future_cov_keys) > 0:
            list_keys = _future_cov_keys.copy()
        if key == "future_covariates":
            _future_cov_keys = list_keys

        if not all(set(list_keys).issubset(d[key].keys()) for d in list_inputs):
            raise ValueError("Expected all samples in `covars` dicts to have identical covariate keys.")
        if key == "past_covariates" and len(_future_cov_keys) == 0:
            if any(set(d[key].keys()) != set(list_keys) for d in list_inputs):
                raise ValueError("Expected all samples in `past_covariates` dicts to have identical covariate keys.")

        out = []
        for i, d in enumerate(list_inputs):
            series_list = [_to_1d_dict_covariate(d[key][k], i, key, k) for k in list_keys]
            if len({len(s) for s in series_list}) > 1:
                raise ValueError(
                    f"For sample {i}, all covariates in `{key}` must have the same length."
                )
            out.append(torch.stack(series_list, dim=0).unsqueeze(-1))  # (c, t, 1)

        # if all samples have the same covariate length, stack along batch dimension:
        if all(x.shape == out[0].shape for x in out):
            out = torch.stack(out, dim=0)  # (bs, c, t, 1)

    return out, _future_cov_keys


def _past_and_future_covariates(covars: list[dict]) -> list[torch.Tensor] | None:
    """Every past covariate, extended over the horizon: by its future values when it is a
    known-future covariate, by NaN when it is past-only. One `(C, T_ctx + H, 1)` tensor per sample
    (or `(C, T_ctx, 1)` when no sample supplies `future_covariates`).
    Aligns channels strictly by key name across samples (EDF-Lab/ts-icl PR #6 / issue #5, @lenzone91).
    """
    first_past = covars[0].get("past_covariates") or {}
    if not isinstance(first_past, dict):
        raise ValueError("Expected `past_covariates` to be a dictionary")
    past_keys = list(first_past.keys())
    if len(past_keys) == 0:
        if any(len(d.get("past_covariates") or {}) > 0 or len(d.get("future_covariates") or {}) > 0 for d in covars):
            raise ValueError("Expected all samples in `past_covariates` dicts to have identical covariate keys.")
        return None

    future_example = next(
        (d["future_covariates"] for d in covars if isinstance(d.get("future_covariates"), dict) and len(d["future_covariates"]) > 0),
        None,
    )
    H = 0
    if future_example is not None:
        first_fk = next(iter(future_example))
        H = len(_to_1d_dict_covariate(future_example[first_fk], 0, "future_covariates", first_fk))

    out = []
    for i, d in enumerate(covars):
        past = d.get("past_covariates")
        future = d.get("future_covariates") or {}
        if not isinstance(past, dict) or set(past.keys()) != set(past_keys):
            raise ValueError(
                f"sample {i}: expected `past_covariates` keys {past_keys}, got {list(past.keys()) if isinstance(past, dict) else type(past)}"
            )
        if not isinstance(future, dict):
            raise ValueError(f"sample {i}: expected `future_covariates` to be a dict")
        if not set(future.keys()).issubset(past_keys):
            orphans = [k for k in future if k not in past_keys]
            raise ValueError(f"sample {i}: future_covariates {orphans} have no history in past_covariates")

        past_tensors = {k: _to_1d_dict_covariate(past[k], i, "past_covariates", k) for k in past_keys}
        if len({len(t) for t in past_tensors.values()}) > 1:
            raise ValueError(f"sample {i}: all `past_covariates` must have the same length")

        rows = []
        for k in past_keys:
            x = past_tensors[k]
            if H > 0:
                if k in future:
                    f = _to_1d_dict_covariate(future[k], i, "future_covariates", k)
                    if len(f) != H:
                        raise ValueError(f"sample {i}: future_covariates['{k}'] has {len(f)} values, expected {H}")
                else:
                    f = torch.full((H,), float("nan"), dtype=torch.float32)
                rows.append(torch.cat([x, f]))
            else:
                rows.append(x)
        out.append(torch.stack(rows, dim=0).unsqueeze(-1))
    return out


def validate_covar_inputs(
    covars: list | torch.Tensor | np.ndarray | pd.DataFrame | None,
    keep_past_only: bool = False
) -> Tuple[bool, list | torch.Tensor | None]:
    """Check dims and standardize all covariate tensor shapes.

    Parameters
    ----------
    covars : list | torch.Tensor | np.ndarray | pd.DataFrame | None
        Covariates of shape `(T, C)` or `(C, T, 1)`
        (possibly with an extra batch dimension)

    keep_past_only : bool
        Keep the past-only covariates (`past_covariates` without `future_covariates`), with NaN
        on the horizon, instead of dropping them (for models with `cov_mode="rows"`).

    Returns
    -------
    is_cov_tensor : bool
        True if returned covariate is a batch Tensor.
    covar : torch.Tensor or List[torch.Tensor] or None
        Tensor of covariates of shape `(bs, C, T, 1)` if all aligned,
        other a list of covariates of shape `(1, C, T, 1)`.
    """
    if covars is None:
        return True, None

    if isinstance(covars, pd.DataFrame):
        # EDF-Lab/ts-icl issue #18 (reported by @lenzone91): keep raw DataFrame rejected (per
        # `test_invalid_covar_inputs_format_raise_value_error`) with an actionable message explaining
        # how to disambiguate `(batch, covar_length)` from `(covar_length, num_covariates)`.
        raise ValueError(
            "Passing a raw DataFrame as `covars` is not supported because `(batch, covar_length)` vs. "
            "`(covar_length, num_covariates)` is ambiguous; pass `[df]` (list of DataFrames, one per sample) "
            "or `df.to_numpy()`."
        )

    if isinstance(covars, (np.ndarray, torch.Tensor)):
        covars = _to_float32_tensor(covars, name="covars")

    elif isinstance(covars, list):
        if len(covars) == 0:
            raise ValueError("`covars` is an empty list: give at least one covariate series or None")

        if isinstance(covars[0], dict):
            if not all(isinstance(d, dict) for d in covars):
                raise ValueError("All elements in dictionary `covars` must be dicts")

            if "past_covariates" not in covars[0]:
                warn("no past covariates provided, skip all covariates for forecast")
                return True, None
            elif keep_past_only:
                covars = _past_and_future_covariates(covars)
                if covars is None:
                    return True, None
            else:
                _future_cov_keys: list = []
                future_covars = None
                if "future_covariates" in covars[0]:
                    future_covars, _future_cov_keys = _list_dict_inputs_utils(
                        covars, key="future_covariates", _future_cov_keys=_future_cov_keys
                    )

                past_covars, _future_cov_keys = _list_dict_inputs_utils(
                    covars, key="past_covariates", _future_cov_keys=_future_cov_keys
                )
                if past_covars is None:
                    return True, None

                if isinstance(past_covars, torch.Tensor) and isinstance(future_covars, torch.Tensor):
                    if past_covars.shape[1] != future_covars.shape[1]:
                        raise ValueError(
                            f"Past and future covariates do not match, shapes {past_covars.shape} vs {future_covars.shape}. "
                            "Current version assumes the same set of covariates are observed in past-only and future."
                        )
                    covars = torch.cat([past_covars, future_covars], dim=-2)  # (b, c, t, 1)

                elif future_covars is not None:
                    # EDF-Lab/ts-icl issue #10: histories of different lengths give a list of past covariates and a
                    # tensor of future ones; take both sample by sample.
                    past_l = list(past_covars) if isinstance(past_covars, torch.Tensor) else past_covars
                    future_l = list(future_covars) if isinstance(future_covars, torch.Tensor) else future_covars
                    covars = [
                        torch.cat([x_c, x_t], dim=-2) for x_c, x_t in zip(past_l, future_l)
                    ]  # (c, t, 1)
                else:
                    covars = past_covars
        else:
            covars = [_to_float32_tensor(x, name=f"covars[{i}]") for i, x in enumerate(covars)]

        if isinstance(covars, list) and all(val.shape == covars[0].shape for val in covars):
            covars = torch.stack(covars, dim=0)  # (bs, T, c) or (bs, c, T, 1)
    else:
        raise ValueError(f"Unsupported `covars` type {type(covars)}")

    # case 1: batched tensor:
    is_cov_tensor = True
    if isinstance(covars, torch.Tensor):
        if covars.ndim == 1:
            covars = rearrange(covars, "t -> 1 1 t 1")  # (bs, c, t, 1)
        elif covars.ndim == 2:
            covars = rearrange(covars, "b t -> b 1 t 1")  # (bs, c, t, 1)
        elif covars.ndim == 3:
            covars = rearrange(covars, "b t c -> b c t 1")  # (bs, c, t, 1)
        elif covars.ndim == 4:
            if covars.shape[-1] != 1:
                raise ValueError(f"4D `covars` tensor must have trailing dimension 1, got shape {tuple(covars.shape)}")
        else:
            raise ValueError(f"Expected 1D to 4D `covars` tensor, got shape {tuple(covars.shape)}")

    # case 2: list of irregular-length covariate tensors:
    elif isinstance(covars, list):
        standardized = []
        for i, x in enumerate(covars):
            if x.ndim == 1:
                standardized.append(rearrange(x, "t -> 1 1 t 1"))
            elif x.ndim == 2:
                standardized.append(rearrange(x, "t c -> 1 c t 1"))
            elif x.ndim == 3:
                if x.shape[-1] != 1:
                    raise ValueError(f"`covars[{i}]` 3D tensor must have trailing dimension 1, got shape {tuple(x.shape)}")
                standardized.append(rearrange(x, "c t 1 -> 1 c t 1"))
            else:
                raise ValueError(f"`covars[{i}]` must be 1D, 2D, or 3D, got shape {tuple(x.shape)}")
        cov_counts = [x.shape[1] for x in standardized]
        if len(set(cov_counts)) > 1:
            raise ValueError(
                f"All elements in `covars` list must have the same number of covariates, got {cov_counts}"
            )
        covars = standardized
        is_cov_tensor = False

    return is_cov_tensor, covars


def check_dict_covariate_lengths(inputs, prediction_length: int) -> None:
    """EDF-Lab/ts-icl issue #13: dictionary inputs whose past / future covariate lengths are wrong were accepted as
    long as their sum matched context + horizon, turning declared future values into history. Every sample is now
    checked on its own: each past covariate has the length of its target, each future covariate the horizon, and a
    known-future covariate also has a history."""
    if not (isinstance(inputs, list) and len(inputs) and isinstance(inputs[0], dict)):
        return
    for i, x in enumerate(inputs):
        if not isinstance(x, dict) or "target" not in x:
            continue
        T = int(_to_float32_tensor(x["target"], name=f"inputs[{i}]['target']").shape[0])
        past, future = x.get("past_covariates") or {}, x.get("future_covariates") or {}
        for kind, covs, n in (("past_covariates", past, T), ("future_covariates", future, prediction_length)):
            if not isinstance(covs, dict):
                continue
            for k, v in covs.items():
                L = len(_to_1d_dict_covariate(v, i, kind, k))
                if L != n:
                    raise ValueError(
                        f"sample {i}: {kind}['{k}'] has {L} values, expected {n} "
                        f"({'the target history' if kind == 'past_covariates' else 'prediction_length'})"
                    )
        if isinstance(past, dict) and isinstance(future, dict):
            orphans = [k for k in future if k not in past]
            if orphans:
                raise ValueError(f"sample {i}: future_covariates {orphans} have no history in past_covariates")
