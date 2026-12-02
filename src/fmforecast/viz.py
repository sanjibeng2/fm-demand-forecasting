"""Plot helpers (matplotlib, saved to PNG)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .data.schema import ID, TARGET, TS  # noqa: E402


def plot_forecasts(
    history: pd.DataFrame,
    forecasts: pd.DataFrame,
    items: Sequence[str],
    path: str | Path,
    label_col: str | None = "model",
    lookback: int = 52,
    title: str = "",
):
    n = len(items)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.8 * n), squeeze=False)
    for ax, item in zip(axes[:, 0], items):
        f_all = forecasts[forecasts[ID] == item]
        h = history[(history[ID] == item) & (history[TS] <= f_all[TS].max())].sort_values(TS).tail(lookback)
        ax.plot(h[TS], h[TARGET], color="black", lw=1.2, label="actual")
        groups = f_all.groupby(label_col) if label_col and label_col in f_all else [("forecast", f_all)]
        for lbl, f in groups:
            f = f.sort_values(TS)
            line, = ax.plot(f[TS], f["mean"], lw=1.5, label=str(lbl))
            if "q0.1" in f and "q0.9" in f and f["q0.1"].notna().all():
                ax.fill_between(f[TS], f["q0.1"], f["q0.9"], color=line.get_color(), alpha=0.15)
        ax.set_title(f"{item}", fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, ncol=3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
