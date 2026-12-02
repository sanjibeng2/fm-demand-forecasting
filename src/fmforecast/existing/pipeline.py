"""Module 1 - forecasting demand of EXISTING products (enough sales history).

Approach
--------
Zero-shot foundation model per item, evaluated with a rolling-origin backtest:

    cutoff_1          cutoff_2          cutoff_3
  ----|=====H=====|      ...
                     ----|=====H=====|
                                        ----|=====H=====|  <- last window ends at the data end

At each cutoff the model sees only history <= cutoff (no leakage). We compare:
  * univariate   : target history only
  * covariates   : + known-future covariates (price plan, promo calendar, holidays)
and against simple baselines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from ..data.schema import ID, TARGET, TS, infer_freq, split_window
from ..evaluation.metrics import mase_scale, score_table
from ..models.base import DEFAULT_QUANTILES, ForecastModel


@dataclass
class ExistingConfig:
    horizon: int = 13            # one quarter of weekly buckets
    n_windows: int = 4           # number of backtest origins
    step: int = 13               # spacing between origins (periods)
    min_history: int = 52        # an item counts as "existing" with >= this many periods of history
    quantiles: Sequence[float] = field(default_factory=lambda: list(DEFAULT_QUANTILES))


def backtest_cutoffs(sales: pd.DataFrame, cfg: ExistingConfig) -> list[pd.Timestamp]:
    step = infer_freq(sales)
    last = sales[TS].max()
    return sorted(last - step * (cfg.horizon + i * cfg.step) for i in range(cfg.n_windows))


def eligible_items(context: pd.DataFrame, actuals: pd.DataFrame, cfg: ExistingConfig) -> list[str]:
    hist = context.groupby(ID).size()
    fut = actuals.groupby(ID).size()
    ok = hist[hist >= cfg.min_history].index.intersection(fut[fut == cfg.horizon].index)
    return list(ok)


def run_backtest(
    sales: pd.DataFrame,
    models: dict[str, tuple[ForecastModel, Sequence[str]]],
    cfg: ExistingConfig | None = None,
    max_items: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """models: {label: (model, covariates)}.  Returns all forecasts joined with actuals."""
    cfg = cfg or ExistingConfig()
    step = infer_freq(sales)
    all_covs = sorted({c for _, covs in models.values() for c in covs})
    rows = []
    for cutoff in backtest_cutoffs(sales, cfg):
        context, future, actuals = split_window(sales, cutoff, cfg.horizon, all_covs, step)
        items = eligible_items(context, actuals, cfg)
        if max_items and len(items) > max_items:
            items = list(np.random.default_rng(seed).choice(items, max_items, replace=False))
        ctx = context[context[ID].isin(items)]
        fut = future[future[ID].isin(items)]
        act = actuals[actuals[ID].isin(items)]
        scale = mase_scale(ctx)
        for label, (model, covs) in models.items():
            pred = model.predict(ctx, cfg.horizon, future=fut if covs else None,
                                 covariates=covs, quantiles=cfg.quantiles)
            pred = pred.merge(act, on=[ID, TS], how="inner")
            pred["model"] = label
            pred["cutoff"] = cutoff
            pred["h"] = pred.groupby(ID).cumcount() + 1
            pred = pred.merge(scale, left_on=ID, right_index=True, how="left")
            pred["abs_err_scaled"] = np.abs(pred[TARGET] - pred["mean"]) / pred["mase_scale"].replace(0, np.nan)
            rows.append(pred)
            print(f"  cutoff {cutoff.date()}  {label:<28s} items={len(items)}")
    return pd.concat(rows, ignore_index=True)


def summarize(forecasts: pd.DataFrame, quantiles=DEFAULT_QUANTILES) -> pd.DataFrame:
    overall = score_table(forecasts, ["model"], quantiles).sort_values("WQL" if "WQL" in forecasts else "WAPE")
    return overall


def forecast_future(
    sales: pd.DataFrame,
    model: ForecastModel,
    horizon: int,
    future_covariates: pd.DataFrame | None = None,
    covariates: Sequence[str] | None = None,
    quantiles=DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Production call: forecast beyond the end of the data.

    future_covariates must contain the *planned* values (price list, promo calendar,
    holiday flags) for every item and every future period.
    """
    return model.predict(sales, horizon, future=future_covariates, covariates=covariates, quantiles=quantiles)
