"""Module 1 experiment: existing products, with vs without covariates.

Every model in --models is run twice: univariate and with --covariates
(unless the model has no covariate support).

usage:
  python scripts/run_existing.py --data data/synthetic --models seasonal_naive covariate_regression chronos2
  python scripts/run_existing.py --data data/m5_weekly --covariates price holiday snap_days --models chronos2 timesfm2.5
"""
import argparse
from pathlib import Path

import pandas as pd

from fmforecast.data.schema import covariate_columns, validate_sales
from fmforecast.existing import ExistingConfig, run_backtest, summarize
from fmforecast.models import get_model
from fmforecast.viz import plot_forecasts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--models", nargs="+", default=["seasonal_naive", "covariate_regression", "chronos2"])
    ap.add_argument("--covariates", nargs="*", default=None, help="default: all covariate columns in sales.csv")
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--n-windows", type=int, default=4)
    ap.add_argument("--min-history", type=int, default=52)
    ap.add_argument("--max-items", type=int, default=None, help="subsample items per window (speed)")
    ap.add_argument("--out", default="results/existing")
    a = ap.parse_args()

    sales = validate_sales(pd.read_csv(Path(a.data) / "sales.csv"))
    covs = a.covariates if a.covariates is not None else covariate_columns(sales)
    print("covariates:", covs)

    models = {}
    for name in a.models:
        m = get_model(name)
        models[f"{m.name}"] = (m, [])
        if m.supports_covariates and covs:
            models[f"{m.name} + covariates"] = (m, covs)

    cfg = ExistingConfig(horizon=a.horizon, n_windows=a.n_windows, step=a.horizon, min_history=a.min_history)
    fc = run_backtest(sales, models, cfg, max_items=a.max_items)
    table = summarize(fc)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out / "backtest_forecasts.csv", index=False)
    table.to_csv(out / "metrics.csv", index=False)
    print("\n=== Existing products - backtest summary (lower is better; Cov80 target 0.80) ===")
    print(table.round(3).to_string(index=False))

    last = fc[fc["cutoff"] == fc["cutoff"].max()]
    items = last.groupby("item_id")["target"].sum().sort_values(ascending=False).index[:4].tolist()
    plot_forecasts(sales, last, items, out / "example_forecasts.png", title="Existing products - last backtest window")
    print(f"\nsaved -> {out.resolve()}")


if __name__ == "__main__":
    main()
