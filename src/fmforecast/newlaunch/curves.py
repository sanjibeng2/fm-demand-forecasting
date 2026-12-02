"""Launch-curve extraction: re-index every product's sales by *age* (periods since launch).

A launch curve is   curve_i(a) = sales of product i in its a-th period after launch.
We split it into   level_i  (mean over the first `level_window` periods)
             and   shape_i(a) = curve_i(a) / level_i
so that "how big" (predictable from attributes) is separated from "what trajectory"
(borrowed from similar products).
"""
from __future__ import annotations

import pandas as pd

from ..data.schema import ID, LAUNCH, TARGET, TS, age_in_periods


def category_totals(sales: pd.DataFrame, products: pd.DataFrame, category_col: str) -> pd.DataFrame:
    """Total demand per (category, timestamp)."""
    s = sales[[ID, TS, TARGET]].merge(products[[ID, category_col]], on=ID)
    return s.groupby([category_col, TS], as_index=False)[TARGET].sum().rename(columns={TARGET: "category_total"})


def launch_curves(
    sales: pd.DataFrame,
    products: pd.DataFrame,
    cutoff: pd.Timestamp,
    max_age: int,
    step: pd.Timedelta,
    value: str = "volume",
    category_col: str = "category",
    exclude: set[str] | None = None,
) -> pd.DataFrame:
    """Matrix [n_products x max_age] of launch curves, using only data <= cutoff.

    value = "volume" -> units sold
    value = "share"  -> units / category total in the same period
    Only products whose launch is observed (launch >= data start) and whose first
    `max_age` periods are complete by `cutoff` are used.
    """
    data_start = sales[TS].min()
    p = products[(products[LAUNCH] >= data_start) & (products[LAUNCH] + step * (max_age - 1) <= cutoff)]
    if exclude:
        p = p[~p[ID].isin(exclude)]
    s = sales[(sales[ID].isin(p[ID])) & (sales[TS] <= cutoff)][[ID, TS, TARGET]].merge(p[[ID, LAUNCH]], on=ID)
    s["age"] = age_in_periods(s[TS], s[LAUNCH], step)
    s = s[(s["age"] >= 0) & (s["age"] < max_age)]
    if value == "share":
        tot = category_totals(sales[sales[TS] <= cutoff], products, category_col)
        s = s.merge(products[[ID, category_col]], on=ID).merge(tot, on=[category_col, TS])
        s["val"] = s[TARGET] / s["category_total"].clip(lower=1e-9)
    else:
        s["val"] = s[TARGET]
    mat = s.pivot_table(index=ID, columns="age", values="val", aggfunc="sum")
    return mat.reindex(columns=range(max_age)).fillna(0.0)
