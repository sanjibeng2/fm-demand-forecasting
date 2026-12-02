"""Canonical data schema used across the project.

Sales (long format, one row per item per period):
    item_id | timestamp | target | <dynamic covariates ...>

Products (static attributes, one row per item):
    item_id | launch_date | <categorical / numeric attributes ...>

Every loader (synthetic, M5, your own ERP extract) must produce these two frames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ID = "item_id"
TS = "timestamp"
TARGET = "target"
LAUNCH = "launch_date"


def covariate_columns(sales: pd.DataFrame) -> list[str]:
    """All columns except id / timestamp / target are treated as dynamic covariates."""
    return [c for c in sales.columns if c not in (ID, TS, TARGET)]


def validate_sales(sales: pd.DataFrame) -> pd.DataFrame:
    missing = {ID, TS, TARGET} - set(sales.columns)
    if missing:
        raise ValueError(f"sales frame is missing columns: {missing}")
    out = sales.copy()
    out[TS] = pd.to_datetime(out[TS])
    out[ID] = out[ID].astype(str)
    if out.duplicated([ID, TS]).any():
        raise ValueError("duplicate (item_id, timestamp) rows found")
    return out.sort_values([ID, TS]).reset_index(drop=True)


def validate_products(products: pd.DataFrame) -> pd.DataFrame:
    if ID not in products.columns or LAUNCH not in products.columns:
        raise ValueError(f"products frame needs '{ID}' and '{LAUNCH}' columns")
    out = products.copy()
    out[ID] = out[ID].astype(str)
    out[LAUNCH] = pd.to_datetime(out[LAUNCH])
    return out.reset_index(drop=True)


def infer_freq(sales: pd.DataFrame) -> pd.Timedelta:
    """Most common step between consecutive timestamps (weekly data -> 7 days)."""
    diffs = sales.sort_values([ID, TS]).groupby(ID)[TS].diff().dropna()
    if diffs.empty:
        return pd.Timedelta(days=7)
    return diffs.mode().iloc[0]


def age_in_periods(ts: pd.Series, launch: pd.Series, step: pd.Timedelta) -> pd.Series:
    """Periods since launch (0 = launch period)."""
    return np.round((pd.to_datetime(ts) - pd.to_datetime(launch)) / step).astype(int)


def split_window(
    sales: pd.DataFrame,
    cutoff: pd.Timestamp,
    horizon: int,
    covariates: list[str] | None,
    step: pd.Timedelta | None = None,
):
    """Split into (context, future_covariates, actuals) at a forecast origin.

    context  : rows with timestamp <= cutoff (target + covariates)
    future   : rows in (cutoff, cutoff + horizon*step] with covariates only
               (these must be *known in advance*: planned price, promo calendar, holidays)
    actuals  : same rows as future but with the target, for scoring
    """
    step = step or infer_freq(sales)
    end = cutoff + horizon * step
    context = sales[sales[TS] <= cutoff]
    window = sales[(sales[TS] > cutoff) & (sales[TS] <= end)]
    cov = covariates or []
    future = window[[ID, TS] + cov].copy()
    actuals = window[[ID, TS, TARGET]].copy()
    return context, future, actuals
