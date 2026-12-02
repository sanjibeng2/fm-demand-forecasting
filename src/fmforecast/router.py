"""Production entry point: forecast a whole portfolio and route each product
to the right module based on how much history it has.

    n_history >= min_history          -> existing module (FM, with covariates)
    0 <= n_history < min_history      -> new-launch module (attribute/analog prior + FM calibration)
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd

from .data.schema import ID, TARGET, TS, infer_freq
from .models.base import DEFAULT_QUANTILES, ForecastModel
from .newlaunch.forecaster import NewLaunchConfig, NewProductForecaster


def forecast_portfolio(
    sales: pd.DataFrame,
    products: pd.DataFrame,
    future_plan: pd.DataFrame,
    fm: ForecastModel,
    horizon: int,
    covariates: Sequence[str] = (),
    min_history: int = 26,
    launch_cfg: NewLaunchConfig | None = None,
    launch_method: str = "analog",
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """
    sales       : full history (item_id, timestamp, target, covariates)
    products    : attributes + launch_date for every product (incl. not-yet-launched ones)
    future_plan : item_id, timestamp + planned covariates for the horizon
                  (include rows for upcoming launches from their launch week)
    """
    covs = list(covariates)
    n_hist = sales.groupby(ID).size().reindex(future_plan[ID].unique()).fillna(0).astype(int)
    existing = n_hist[n_hist >= min_history].index
    new = n_hist[n_hist < min_history].index
    out = []
    if len(existing):
        ctx = sales[sales[ID].isin(existing)]
        fut = future_plan[future_plan[ID].isin(existing)]
        pred = fm.predict(ctx, horizon, future=fut if covs else None, covariates=covs, quantiles=quantiles)
        out.append(pred.assign(module="existing", n_history=pred[ID].map(n_hist)))
    if len(new):
        cfg = launch_cfg or NewLaunchConfig(horizon=horizon, quantiles=list(quantiles))
        cutoff = sales[TS].max()
        nf = NewProductForecaster(fm, cfg, launch_method, covs).fit(sales, products, cutoff, exclude=set(new))
        fut = future_plan[future_plan[ID].isin(new)].groupby(ID).head(horizon)
        hist = sales[sales[ID].isin(new)]
        pred = nf.predict(hist, fut, products[products[ID].isin(new)])
        out.append(pred.drop(columns=["component"]).assign(module="new_launch"))
    return pd.concat(out, ignore_index=True)
