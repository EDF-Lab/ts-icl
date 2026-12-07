from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


def make_table(output_path: Path, variants: Sequence[str], metrics_filename: str = "metrics.csv") -> pd.DataFrame:
    """
    Scan `output_path/<dataset>/resample_<i>/metrics.csv` and aggregate them: one row per dataset with the accuracy of
    each variant averaged over the resamples done, the number of resamples, and the mean time per resample. The last
    rows are the mean accuracy over the datasets and the mean rank of each variant (1 = best, ties averaged).
    """

    rows = []
    for dataset_dir in sorted(Path(output_path).iterdir(), key=lambda p: p.name.lower()):
        if not dataset_dir.is_dir():
            continue
        files = sorted(dataset_dir.glob(f"resample_*/{metrics_filename}"))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        row = {"Dataset": dataset_dir.name, "resamples": len(df)}
        row.update({v: df[v].mean() for v in variants if v in df.columns})
        row["Time (s)"] = df["Time (s)"].mean() if "Time (s)" in df.columns else np.nan
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    table = pd.DataFrame(rows)
    cols = [v for v in variants if v in table.columns]
    table.loc["mean", cols] = table[cols].mean()
    table.loc["rank", cols] = table.loc[table.index[:-1], cols].rank(axis=1, ascending=False).mean()
    table.loc["mean", "resamples"] = table["resamples"].iloc[:-2].sum()
    return table
