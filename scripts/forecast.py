"""Production forecast for the whole portfolio (existing + new launches) using a plan file.

usage:
  python scripts/forecast.py --data data/synthetic --fm chronos2 --horizon 13
  -> results/forecast/forecast.csv   (item_id, timestamp, mean, q0.1, q0.5, q0.9, module, n_history)
If data/<..>/future_actuals.csv exists (synthetic demo), the forecast is also scored.
"""
import argparse
from pathlib import Path

import pandas as pd

from fmforecast.data.schema import covariate_columns, validate_products, validate_sales
from fmforecast.evaluation import score_table
from fmforecast.models import get_model
from fmforecast.newlaunch import NewLaunchConfig
from fmforecast.router import forecast_portfolio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--fm", default="chronos2")
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--min-history", type=int, default=26)
    ap.add_argument("--launch-method", default="analog", choices=["analog", "category_share"])
    ap.add_argument("--out", default="results/forecast")
    a = ap.parse_args()

    d = Path(a.data)
    sales = validate_sales(pd.read_csv(d / "sales.csv"))
    products = validate_products(pd.read_csv(d / "products.csv"))
    plan = pd.read_csv(d / "future_plan.csv", parse_dates=["timestamp"])
    plan["item_id"] = plan["item_id"].astype(str)
    covs = [c for c in covariate_columns(sales) if c in plan.columns]
    fm = get_model(a.fm)

    cfg = NewLaunchConfig(horizon=a.horizon, max_age=a.min_history + a.horizon + 1)
    fc = forecast_portfolio(sales, products, plan, fm, a.horizon, covs, a.min_history, cfg, a.launch_method)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out / "forecast.csv", index=False)
    print(fc.groupby("module")["item_id"].nunique().rename("items"))

    if (d / "future_actuals.csv").exists():
        act = pd.read_csv(d / "future_actuals.csv", parse_dates=["timestamp"])
        act["item_id"] = act["item_id"].astype(str)
        scored = fc.merge(act, on=["item_id", "timestamp"])
        print(score_table(scored, ["module"]).round(3).to_string(index=False))
    print(f"saved -> {(out / 'forecast.csv').resolve()}")


if __name__ == "__main__":
    main()
