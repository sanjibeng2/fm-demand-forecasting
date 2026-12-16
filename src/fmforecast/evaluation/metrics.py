"""Forecast accuracy metrics (computed over a whole group, i.e. volume-weighted).

WAPE   = sum|y - yhat| / sum y                    (point accuracy, robust to intermittent items)
Bias   = sum(yhat - y) / sum y                    (+ = over-forecast)
MASE   = MAE / MAE of seasonal naive in-sample    (scale free; existing products only)
WQL    = mean_q [ 2 * sum pinball_q ] / sum y     (probabilistic accuracy; lower is better)
Cov80  = share of actuals inside [q0.1, q0.9]     (calibration; target ~0.80)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..data.schema import ID, TARGET, TS
from ..models.base import qcol


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> np.ndarray:
    d = y - q_pred
    return np.maximum(q * d, (q - 1) * d)


def score(df: pd.DataFrame, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> pd.Series:
    """df needs columns target, mean, q* ."""
    y = df[TARGET].to_numpy(float)
    f = df["mean"].to_numpy(float)
    denom = max(np.abs(y).sum(), 1e-9)
    out = {
        "n_rows": len(df),
        "WAPE": np.abs(y - f).sum() / denom,
        "Bias": (f - y).sum() / denom,
        "WQL": np.nan,
        "Cov80": np.nan,
    }
    qs = [q for q in quantiles if qcol(q) in df.columns and df[qcol(q)].notna().all()]
    if qs:
        out["WQL"] = np.mean([2 * pinball(y, df[qcol(q)].to_numpy(float), q).sum() / denom for q in qs])
    if 0.1 in qs and 0.9 in qs:
        out["Cov80"] = float(((y >= df[qcol(0.1)]) & (y <= df[qcol(0.9)])).mean())
    return pd.Series(out)


def mase_scale(history: pd.DataFrame, season: int = 52) -> pd.Series:
    """Per-item in-sample MAE of the seasonal naive (falls back to lag-1 naive)."""
    def _s(g):
        y = g.sort_values(TS)[TARGET].to_numpy(float)
        m = season if len(y) > season + 4 else 1
        return np.mean(np.abs(y[m:] - y[:-m])) if len(y) > m else np.nan
    return history.groupby(ID).apply(_s, include_groups=False).rename("mase_scale")


def score_table(df: pd.DataFrame, by: Sequence[str], quantiles=(0.1, 0.5, 0.9)) -> pd.DataFrame:
    res = df.groupby(list(by)).apply(lambda g: score(g, quantiles), include_groups=False)
    if "abs_err_scaled" in df.columns:
        res["MASE"] = df.groupby(list(by))["abs_err_scaled"].mean()
    return res.reset_index()
