"""Module 2 experiment: new products with 0, 1, 4, 8 weeks of history.

usage:
  python scripts/run_new_launch.py --data data/synthetic --fm chronos2_xlearn
  python scripts/run_new_launch.py --data data/synthetic --fm covariate_regression     # no GPU / no torch
  # M5 has thin attributes -> set them explicitly:
  python scripts/run_new_launch.py --data data/m5_weekly --fm chronos2 \
      --cat-cols dept_id cat_id price_band --num-cols list_price --category-col dept_id \
      --covariates price holiday snap_days
"""
import argparse
from pathlib import Path

import pandas as pd

from fmforecast.data.schema import validate_products, validate_sales
from fmforecast.models import get_model
from fmforecast.newlaunch import NewLaunchConfig, run_launch_backtest
from fmforecast.viz import plot_forecasts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--fm", default="chronos2_xlearn", help="model used for calibration / category forecasts")
    ap.add_argument("--methods", nargs="+", default=["analog", "category_share"])
    ap.add_argument("--n-history", nargs="+", type=int, default=[0, 1, 4, 8])
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--covariates", nargs="*", default=["price", "promo", "holiday"])
    ap.add_argument("--cat-cols", nargs="*", default=["category", "brand", "brand_tier", "pack_size"])
    ap.add_argument("--num-cols", nargs="*", default=["list_price", "is_line_extension"])
    ap.add_argument("--category-col", default="category")
    ap.add_argument("--out", default="results/new_launch")
    a = ap.parse_args()

    sales = validate_sales(pd.read_csv(Path(a.data) / "sales.csv"))
    products = validate_products(pd.read_csv(Path(a.data) / "products.csv"))
    covs = [c for c in a.covariates if c in sales.columns]
    fm = get_model(a.fm) if a.fm.lower() != "none" else None
    cfg = NewLaunchConfig(
        horizon=a.horizon, max_age=max(a.n_history) + a.horizon + 1,
        cat_cols=a.cat_cols, num_cols=a.num_cols, category_col=a.category_col,
        match_on=[a.category_col],
        category_covariates=[c for c in ("holiday", "snap_days") if c in sales.columns],
    )
    fc, table = run_launch_backtest(sales, products, fm, cfg, n_history_list=a.n_history,
                                    methods=a.methods, covariates=covs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out / "backtest_forecasts.csv", index=False)
    table.to_csv(out / "metrics.csv", index=False)
    print("\n=== New launches - accuracy by weeks of history available (lower is better) ===")
    print(table.round(3).to_string(index=False))

    for n in a.n_history:
        sub = fc[(fc["n_history"] == n) & ~fc["method"].str.startswith("benchmark")]
        items = sub["item_id"].drop_duplicates().head(4).tolist()
        plot_forecasts(sales, sub, items, out / f"launch_forecasts_n{n}.png", label_col="method",
                       lookback=a.horizon + n + 4, title=f"New launches - {n} weeks of history")
    print(f"\nsaved -> {out.resolve()}")


if __name__ == "__main__":
    main()
