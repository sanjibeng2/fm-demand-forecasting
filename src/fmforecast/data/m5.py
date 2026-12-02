"""Loader for the M5 (Walmart) dataset -> canonical weekly schema.

Download the raw files once (needs a free Kaggle account + accepting the competition rules):

    pip install kaggle
    kaggle competitions download -c m5-forecasting-accuracy -p data/m5
    unzip data/m5/m5-forecasting-accuracy.zip -d data/m5

Files used: calendar.csv, sell_prices.csv, sales_train_evaluation.csv

What M5 gives you:
  * ~3,049 items x 10 stores, daily unit sales 2011-2016
  * covariates: sell_price (weekly, per store-item), SNAP days, calendar events
  * static attributes: dept_id, cat_id (thin - fine for existing products, weak for cold start)
  * many items start selling part-way through the history -> real "new launch" examples

We aggregate one store to weekly item-level series (Walmart weeks, `wm_yr_wk`) and
trim leading zeros so that each series starts at its launch week.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import ID, LAUNCH, TARGET, TS


def load_m5_weekly(
    data_dir: str | Path,
    store_id: str = "CA_1",
    dept_ids: list[str] | None = None,
    min_total_units: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    cal = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    sales_file = data_dir / "sales_train_evaluation.csv"
    if not sales_file.exists():
        sales_file = data_dir / "sales_train_validation.csv"
    raw = pd.read_csv(sales_file)
    raw = raw[raw["store_id"] == store_id]
    if dept_ids:
        raw = raw[raw["dept_id"].isin(dept_ids)]
    state = store_id.split("_")[0]

    day_cols = [c for c in raw.columns if c.startswith("d_")]
    long = raw[["item_id", "dept_id", "cat_id"] + day_cols].melt(
        id_vars=["item_id", "dept_id", "cat_id"], var_name="d", value_name="units"
    )
    long = long.merge(cal[["d", "date", "wm_yr_wk", "event_name_1", f"snap_{state}"]], on="d")

    # calendar features per Walmart week (identical across items)
    week_cal = cal.groupby("wm_yr_wk").agg(
        week_start=("date", "min"),
        n_days=("date", "count"),
        holiday=("event_name_1", lambda s: int(s.notna().any())),
        snap_days=(f"snap_{state}", "sum"),
    ).reset_index()
    week_cal = week_cal[week_cal["n_days"] == 7]  # drop partial weeks

    weekly = long.groupby(["item_id", "wm_yr_wk"], as_index=False)["units"].sum()
    weekly = weekly.merge(week_cal, on="wm_yr_wk", how="inner")

    prices = pd.read_csv(data_dir / "sell_prices.csv")
    prices = prices[prices["store_id"] == store_id][["item_id", "wm_yr_wk", "sell_price"]]
    weekly = weekly.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
    weekly = weekly.sort_values(["item_id", "week_start"])
    weekly["sell_price"] = weekly.groupby("item_id")["sell_price"].transform(lambda s: s.ffill().bfill())

    # trim leading zeros: the first week with a sale is the launch week
    weekly["cum"] = weekly.groupby("item_id")["units"].cumsum()
    weekly = weekly[weekly["cum"] > 0]
    totals = weekly.groupby("item_id")["units"].sum()
    keep = totals[totals >= min_total_units].index
    weekly = weekly[weekly["item_id"].isin(keep)]

    sales = weekly.rename(columns={"week_start": TS, "units": TARGET, "sell_price": "price"})[
        ["item_id", TS, TARGET, "price", "holiday", "snap_days"]
    ].rename(columns={"item_id": ID})
    sales[TARGET] = sales[TARGET].astype(float)
    sales = sales.dropna(subset=["price"]).reset_index(drop=True)

    attrs = raw[["item_id", "dept_id", "cat_id"]].drop_duplicates("item_id").rename(columns={"item_id": ID})
    first = sales.groupby(ID)[TS].min().rename(LAUNCH).reset_index()
    med_price = sales.groupby(ID)["price"].median().rename("list_price").reset_index()
    products = attrs.merge(first, on=ID).merge(med_price, on=ID)
    products["price_band"] = pd.qcut(products["list_price"], 5, labels=False, duplicates="drop").astype(str)
    # Items whose first sale is well after the start of the data are genuine launches.
    data_start = sales[TS].min()
    products["launched_in_window"] = (products[LAUNCH] > data_start + pd.Timedelta(weeks=4)).astype(int)
    last = sales[TS].max()
    products["is_test_launch"] = (
        (products[LAUNCH] >= last - pd.Timedelta(weeks=78)) & (products[LAUNCH] <= last - pd.Timedelta(weeks=30))
    ).astype(int)
    return sales, products
