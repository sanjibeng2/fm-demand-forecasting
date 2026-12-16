"""Generate the synthetic retail dataset.

Outputs (data/synthetic/):
  sales.csv        history: item_id, timestamp, target, price, promo, holiday
  products.csv     attributes + launch_date (+ is_test_launch flag used by the backtest)
  future_plan.csv  next --plan-horizon weeks of *planned* covariates (for production forecasting),
                   including products that launch inside that window (zero history)
  future_actuals.csv  the realised demand for the plan window (only for scoring the demo)

usage: python scripts/make_synthetic.py --out data/synthetic
"""
import argparse
from pathlib import Path

import pandas as pd

from fmforecast.data.synthetic import SyntheticConfig, generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n-existing", type=int, default=240)
    ap.add_argument("--n-test-launches", type=int, default=60)
    ap.add_argument("--n-weeks", type=int, default=208)
    ap.add_argument("--plan-horizon", type=int, default=13)
    ap.add_argument("--n-upcoming", type=int, default=12, help="products launching inside the plan window")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    H = a.plan_horizon
    total = a.n_weeks + H
    cfg = SyntheticConfig(n_existing=a.n_existing, n_test_launches=a.n_test_launches,
                          n_weeks=total, seed=a.seed, test_launch_window=(60 + H, 30 + H))
    sales, products = generate(cfg)
    if a.n_upcoming:
        # products that launch inside the plan window -> zero history at forecast time
        cfg_up = SyntheticConfig(n_existing=0, n_test_launches=a.n_upcoming, n_weeks=total,
                                 seed=a.seed + 1, test_launch_window=(H, 1))
        s_up, p_up = generate(cfg_up)
        for df in (s_up, p_up):
            df["item_id"] = df["item_id"].str.replace("SKU_", "NEW_", regex=False)
        p_up["is_test_launch"] = 0
        sales = pd.concat([sales, s_up], ignore_index=True)
        products = pd.concat([products, p_up], ignore_index=True)
    end_hist = pd.date_range(cfg.start, periods=total, freq="W-SUN")[a.n_weeks - 1]

    hist = sales[sales["timestamp"] <= end_hist]
    fut = sales[sales["timestamp"] > end_hist]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hist.to_csv(out / "sales.csv", index=False)
    products.to_csv(out / "products.csv", index=False)
    fut.drop(columns=["target"]).to_csv(out / "future_plan.csv", index=False)
    fut[["item_id", "timestamp", "target"]].to_csv(out / "future_actuals.csv", index=False)
    print(f"history: {hist.shape}, items={hist.item_id.nunique()}, {hist.timestamp.min().date()} -> {hist.timestamp.max().date()}")
    n_up = fut.loc[fut.item_id.str.startswith("NEW_"), "item_id"].nunique()
    print(f"plan   : {fut.shape}, items={fut.item_id.nunique()} (upcoming launches with no history: {n_up})")
    print(f"written to {out.resolve()}")


if __name__ == "__main__":
    main()
