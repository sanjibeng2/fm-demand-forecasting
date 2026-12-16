"""Leak-free backtest for new-product forecasting.

For every test launch and for every amount of available history n in e.g. {0, 1, 4, 8}:
    forecast origin = launch + (n-1) periods      (n = 0 -> the week before launch)
    forecast the next `horizon` periods and compare with actuals.

The analog pool / attribute models are fitted ONLY on products whose first `max_age`
periods were complete before the earliest test launch, so no test information leaks.
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd

from ..data.schema import ID, LAUNCH, TARGET, TS, infer_freq
from ..evaluation.metrics import score_table
from ..models.base import ForecastModel
from .forecaster import NewLaunchConfig, NewProductForecaster, category_average_benchmark


def build_cases(sales, products, test_items, n_history, horizon, step):
    hist, fut = [], []
    for item in test_items:
        launch = products.loc[products[ID] == item, LAUNCH].iloc[0]
        cutoff = launch + (n_history - 1) * step
        s = sales[sales[ID] == item]
        h = s[s[TS] <= cutoff]
        f = s[(s[TS] > cutoff) & (s[TS] <= cutoff + horizon * step)]
        if len(f) == horizon and len(h) == n_history:
            hist.append(h)
            fut.append(f)
    if not fut:
        return pd.DataFrame(columns=sales.columns), pd.DataFrame(columns=sales.columns)
    return (pd.concat(hist) if hist else sales.iloc[:0]), pd.concat(fut)


def run_launch_backtest(
    sales: pd.DataFrame,
    products: pd.DataFrame,
    fm_model: ForecastModel | None,
    cfg: NewLaunchConfig | None = None,
    test_items: Sequence[str] | None = None,
    n_history_list: Sequence[int] = (0, 1, 4, 8),
    methods: Sequence[str] = ("analog", "category_share"),
    covariates: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or NewLaunchConfig()
    step = infer_freq(sales)
    if test_items is None:
        test_items = products.loc[products["is_test_launch"] == 1, ID].tolist()
    test_items = list(test_items)
    test_prod = products[products[ID].isin(test_items)]
    pool_cutoff = test_prod[LAUNCH].min() - step
    print(f"pool cutoff: {pool_cutoff.date()}  test launches: {len(test_items)}")

    forecasters = {}
    for m in methods:
        if m == "category_share" and fm_model is None:
            continue
        forecasters[m] = NewProductForecaster(fm_model, cfg, m, covariates).fit(
            sales, products, pool_cutoff, exclude=set(test_items))
        print(f"  [{m}] launch curves in pool: {forecasters[m].n_pool}")

    results = []
    for n in n_history_list:
        hist, fut = build_cases(sales, products, test_items, n, cfg.horizon, step)
        if fut.empty:
            continue
        actual = fut[[ID, TS, TARGET]]
        fut_cov = fut.drop(columns=[TARGET])
        np_ = test_prod[test_prod[ID].isin(fut[ID].unique())]
        for m, fc in forecasters.items():
            pred = fc.predict(hist, fut_cov, np_)
            pred["method"] = pred["component"]
            results.append(pred.merge(actual, on=[ID, TS]).assign(n_history=n))
        bench = category_average_benchmark(sales, products[~products[ID].isin(test_items)], pool_cutoff,
                                           fut_cov, np_, cfg.max_age, cfg.category_col)
        results.append(bench.merge(actual, on=[ID, TS]).assign(n_history=n, method="benchmark: category avg curve"))
        if n > 0:  # naive: repeat the mean of the observed weeks
            lvl = hist.groupby(ID)[TARGET].mean().rename("mean")
            naive = actual.merge(lvl, left_on=ID, right_index=True)
            results.append(naive.assign(n_history=n, method="benchmark: mean of observed weeks"))
        print(f"  n_history={n}: {fut[ID].nunique()} products")
    fc = pd.concat(results, ignore_index=True)
    table = score_table(fc, ["n_history", "method"], cfg.quantiles)
    return fc, table
