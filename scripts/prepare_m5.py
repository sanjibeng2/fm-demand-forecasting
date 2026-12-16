"""Convert raw M5 CSVs into the canonical weekly schema.

First download (free Kaggle account, accept the competition rules once in the browser):
    pip install kaggle
    kaggle competitions download -c m5-forecasting-accuracy -p data/m5_raw
    unzip data/m5_raw/m5-forecasting-accuracy.zip -d data/m5_raw

Then:
    python scripts/prepare_m5.py --raw data/m5_raw --store CA_1 --depts FOODS_3 HOUSEHOLD_1 --out data/m5_weekly
"""
import argparse
from pathlib import Path

from fmforecast.data.m5 import load_m5_weekly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/m5_raw")
    ap.add_argument("--store", default="CA_1")
    ap.add_argument("--depts", nargs="*", default=None)
    ap.add_argument("--out", default="data/m5_weekly")
    a = ap.parse_args()
    sales, products = load_m5_weekly(a.raw, a.store, a.depts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sales.to_csv(out / "sales.csv", index=False)
    products.to_csv(out / "products.csv", index=False)
    print(sales.shape, products.shape, "launches in window:", int(products["launched_in_window"].sum()),
          "test launches:", int(products["is_test_launch"].sum()))


if __name__ == "__main__":
    main()
