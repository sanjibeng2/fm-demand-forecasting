"""Build a sample request for the online endpoint from a data folder.

    python azureml/deploy/make_sample_request.py --data data/synthetic_ft --out azureml/deploy/sample_request.json

Picks 3 existing products (last 104 weeks of history), 2 short-history launches and
2 not-yet-launched products (zero history), plus their planned covariates.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic_ft")
    ap.add_argument("--out", default="azureml/deploy/sample_request.json")
    ap.add_argument("--history-weeks", type=int, default=104)
    a = ap.parse_args()
    d = Path(a.data)
    sales = pd.read_csv(d / "sales.csv", parse_dates=["timestamp"])
    products = pd.read_csv(d / "products.csv", parse_dates=["launch_date"])
    plan = pd.read_csv(d / "future_plan.csv", parse_dates=["timestamp"])

    n = sales.groupby("item_id").size()
    existing = n[n >= 104].index[:3].tolist()
    short = n[(n >= 1) & (n < 26)].index[:2].tolist()
    new = sorted(set(plan["item_id"]) - set(sales["item_id"]))[:2]
    items = existing + short + new

    s = sales[sales["item_id"].isin(items)].groupby("item_id").tail(a.history_weeks)
    p = products[products["item_id"].isin(items)].drop(columns=["is_test_launch"], errors="ignore")
    f = plan[plan["item_id"].isin(items)]
    for df in (s, f):
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    p["launch_date"] = p["launch_date"].dt.strftime("%Y-%m-%d")
    payload = {"sales": s.to_dict("records"), "products": p.to_dict("records"), "future_plan": f.to_dict("records")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload))
    print(f"existing={existing} short-history={short} new={new} -> {a.out} ({len(json.dumps(payload)) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
