"""Console output of the fev-bench scripts (tsicl_main.py, tsicl_missing_values.py): a header with the settings as
the pipeline resolved them, one aligned line per task, a progress line every few tasks and a footer. Plain text, no
colours: SLURM writes it to a file.

The CSVs are not touched: the per-task statistics shown here travel in `extra_info[REPORT_KEY]`, removed (`pop_stats`)
before `task.evaluation_summary`.
"""
from __future__ import annotations

import sys
from time import time

import numpy as np

REPORT_KEY = "_report"
SCORES = ("SQL", "MASE", "WQL")              # on each task line
FOOTER_SCORES = ("SQL", "MASE", "WAPE", "WQL")


def pop_stats(extra_info: dict) -> dict:
    """The per-task statistics of `extra_info` (removed from it, so they do not reach the CSVs)."""
    return extra_info.pop(REPORT_KEY, {}) or {}


def duration(s: float) -> str:
    """1.2s, 54s, 12m05s, 3h07m."""
    if s < 10:
        return f"{s:.1f}s"
    if s < 60:
        return f"{s:.0f}s"
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def names(items, limit: int = 5) -> str:
    """'a, b, c' with at most `limit` names, then '… (+n)'."""
    items = [str(x) for x in items]
    more = len(items) - limit
    return ", ".join(items[:limit]) + (f", … (+{more})" if more > 0 else "")


def inference_line(preset: str, o: dict) -> str:
    """'fast: fp32, token budget auto (≈120k tokens), group_ragged, nan_fill=duplicates'."""
    budget = o.get("token_budget")
    if budget is None:
        budget = "none"
    elif budget == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                budget = "auto (2^22 tokens on GPU)"
            else:
                from tsicl.utils.inference import cpu_token_budget
                budget = f"auto (≈{cpu_token_budget() / 1e3:.0f}k tokens, half of the RAM)"
        except Exception:
            budget = "auto"
    parts = [str(o.get("precision")), f"token budget {budget}"]
    if o.get("group_ragged"):
        parts.append("group_ragged")
    parts.append(f"nan_fill={o.get('nan_fill')}")
    for k in ("compile", "cov_repair"):
        if o.get(k):
            parts.append(k)
    return f"{preset}: " + ", ".join(parts)


def tta_line(preset: str | None, ops) -> str:
    """'lite: cat_encoding, sort_quantiles, …', or 'off'."""
    ops = list(ops)
    if not ops:
        return "off"
    return f"{preset}: " + ", ".join(ops) if preset else ", ".join(ops)


def header(title: str, rows: list[tuple[str, str]]) -> None:
    """The title, then `key  value` rows aligned."""
    width = max((len(k) for k, _ in rows), default=0)
    print("\n" + title)
    print("─" * max(len(title), 40))
    for k, v in rows:
        print(f"  {k:<{width}}  {v}")
    print(flush=True)


def _gmean(values) -> float:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x) and x > 0], dtype=float)
    return float(np.exp(np.log(v).mean())) if len(v) else float("nan")


class TaskReport:
    """One aligned line per task, progress every `every` tasks, and the footer."""

    def __init__(self, labels: list[str], every: int = 10):
        self.n = len(labels)
        self.width = max((len(x) for x in labels), default=10)
        self.idx_width = len(str(max(self.n, 1)))
        self.every = every
        self.t0 = time()
        self.done: list[dict] = []
        self.failed: list[str] = []

    def _prefix(self, i: int, label: str) -> str:
        return f"[{i:>{self.idx_width}}/{self.n}] {label:<{self.width}}"

    def task(self, i: int, label: str, summary: dict, stats: dict, time_s: float) -> None:
        """The line of a finished task: size, covariates, scores, time and the running gmean SQL."""
        self.done.append(summary)
        windows = int(summary.get("num_windows") or 0)
        series = stats.get("series_per_window")
        size = f"h={int(summary.get('horizon', 0)):<4} {windows:>3} win {series if series is not None else '?':>5} series"
        cov = stats.get("covariates")
        cov = "cov –" if not cov or cov == (0, 0) else f"cov {cov[0]}p/{cov[1]}k"
        scores = "  ".join(f"{k} {summary.get(k, float('nan')):.3f}" for k in SCORES)
        running = _gmean(s.get("SQL") for s in self.done)
        line = f"{self._prefix(i, label)}  {size}  {cov:<9}  {scores}  {duration(time_s):>7}  | gmean SQL {running:.3f}"
        print(line, flush=True)
        for note in stats.get("notes", []):
            print(f"{' ' * (len(self._prefix(i, label)) + 2)}↳ {note}", flush=True)
        self._progress(i)

    def fail(self, i: int, label: str, err: BaseException) -> None:
        """The line of a failed task (the traceback is printed before it)."""
        self.failed.append(label)
        msg = f"{type(err).__name__}: {err}".splitlines()[0]
        print(f"{self._prefix(i, label)}  FAILED  {msg[:120]}  (traceback above)", flush=True)
        self._progress(i)

    def _progress(self, i: int) -> None:
        if self.every and i % self.every == 0 and i < self.n:
            elapsed = time() - self.t0
            eta = elapsed / i * (self.n - i)
            print(f"{'':>{self.idx_width * 2 + 3}} · {i}/{self.n} tasks, {duration(elapsed)} elapsed, "
                  f"about {duration(eta)} left", flush=True)

    def footer(self, title: str = "Done") -> None:
        """Tasks done / failed, wall time and the geometric means of the scores."""
        line = f"{title}: {len(self.done)}/{self.n} tasks in {duration(time() - self.t0)}"
        if self.failed:
            line += f" · {len(self.failed)} failed ({names(self.failed)})"
        print("\n" + line)
        if self.done:
            scores = "  ".join(f"{k} {_gmean(s.get(k) for s in self.done):.3f}" for k in FOOTER_SCORES)
            print(f"  gmean  {scores}")
        sys.stdout.flush()


# columns of fev's leaderboard shown, with their short names
LEADERBOARD_COLUMNS = {"win_rate": "win rate", "skill_score": "skill score",
                       "median_inference_time_s": "inference (s)", "num_failures": "failures"}


def leaderboard(df, model_name: str, top: int = 5) -> None:
    """The first `top` rows of fev's leaderboard (plus `model_name` if below them), `model_name` marked with →."""
    if df is None or len(df) == 0:
        return
    show = df.head(top)
    if model_name in df.index and model_name not in show.index:
        show = df.loc[list(show.index) + [model_name]]
    cols = [c for c in LEADERBOARD_COLUMNS if c in show.columns]
    show = show[cols].rename(columns=LEADERBOARD_COLUMNS) if cols else show
    show = show.rename_axis(None)
    rank = {name: i for i, name in enumerate(df.index, 1)}
    lines = show.to_string(float_format=lambda x: f"{x:.3f}").splitlines()
    print(f"\nLeaderboard (top {top} of {len(df)}):")
    print("         " + lines[0])
    for name, line in zip(show.index, lines[1:]):
        mark = "→" if name == model_name else " "
        print(f"  {mark} {rank[name]:>3}. {line}")



def ratios(per_ratio: list[tuple[int, TaskReport]]) -> None:
    """The geometric means of each masking ratio, side by side (tsicl_missing_values.py)."""
    print("By masking ratio (gmean over the tasks done):")
    print(f"  {'missing':>7}  {'tasks':>7}  " + "  ".join(f"{k:>6}" for k in FOOTER_SCORES))
    for pct, r in per_ratio:
        scores = "  ".join(f"{_gmean(s.get(k) for s in r.done):>6.3f}" for k in FOOTER_SCORES)
        print(f"  {str(pct) + '%':>7}  {f'{len(r.done)}/{r.n}':>7}  {scores}")
    sys.stdout.flush()
