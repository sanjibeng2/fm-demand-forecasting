"""Synthetic retail demand generator.

Why synthetic?  Public retail datasets rarely contain rich product attributes *and*
many product launches *and* known-future covariates (planned price, promo calendar).
This generator gives full control over all three, and the ground-truth mechanics are
known, so you can check whether a model is really using the covariates.

Demand for product i in week t:

    mu_it = level_i                                  # attribute-driven + idiosyncratic
            * lifecycle(age_it)                      # ramp-up after launch, maturity, decline
            * seasonality_cat(week_of_year)          # category-specific yearly cycle
            * (price_it / list_price_i) ** elasticity_cat
            * (1 + promo_lift_cat * promo_it)        # extra lift on top of the price cut
            * (1 + holiday_lift_cat * holiday_t)
            * trend_cat(t)
    y_it  ~ NegativeBinomial(mean = mu_it, dispersion = 15)

Rows exist only from the launch week onward (like a real ERP extract).

Products:
  * "existing"  products - launched before or during the observed window
  * "test launches"      - launched in the final ~year, used to evaluate cold-start methods
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import ID, LAUNCH, TARGET, TS

CATEGORIES = {
    #               base vol, base price, season amp, peak week, ramp (weeks), elasticity, promo lift, holiday lift, trend/yr
    "beverages":     dict(base=140, price=2.5, amp=0.35, peak=28, ramp=5, elast=-1.8, promo=0.25, hol=0.30, trend=0.04),
    "snacks":        dict(base=100, price=3.0, amp=0.15, peak=50, ramp=4, elast=-1.4, promo=0.35, hol=0.45, trend=0.02),
    "personal_care": dict(base=55,  price=6.0, amp=0.05, peak=10, ramp=10, elast=-0.9, promo=0.15, hol=0.10, trend=0.00),
    "home_care":     dict(base=45,  price=8.0, amp=0.12, peak=14, ramp=12, elast=-1.1, promo=0.20, hol=0.08, trend=-0.02),
}
BRAND_TIERS = {  # price multiplier, volume multiplier
    "value": (0.75, 1.35),
    "standard": (1.00, 1.00),
    "premium": (1.55, 0.60),
}
PACK_SIZES = {  # price multiplier, volume multiplier
    "small": (0.60, 1.40),
    "medium": (1.00, 1.00),
    "large": (1.75, 0.55),
}
BRANDS = {f"brand_{c}": pop for c, pop in zip("ABCDEFGH", [1.5, 1.3, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6])}


@dataclass
class SyntheticConfig:
    n_existing: int = 240
    n_test_launches: int = 60
    n_weeks: int = 208                 # 4 years of weekly data
    start: str = "2022-01-02"          # a Sunday -> weekly 'W-SUN' grid
    test_launch_window: tuple[int, int] = (60, 30)  # test launches happen between T-60 and T-30 weeks
    promo_rate: float = 0.08
    seed: int = 7


def _holiday_weeks(dates: pd.DatetimeIndex) -> np.ndarray:
    """Flag weeks (ending on date) that contain a major US retail holiday."""
    flags = np.zeros(len(dates), dtype=int)
    for i, d in enumerate(dates):
        week = pd.date_range(d - pd.Timedelta(days=6), d)
        for day in week:
            md = (day.month, day.day)
            if md in [(1, 1), (7, 4), (12, 25), (12, 24), (12, 31), (2, 14), (10, 31)]:
                flags[i] = 1
            # Thanksgiving: 4th Thursday of November
            if day.month == 11 and day.weekday() == 3 and 22 <= day.day <= 28:
                flags[i] = 1
            # Memorial day / Labor day (first Monday of September, last Monday of May)
            if day.month == 5 and day.weekday() == 0 and day.day >= 25:
                flags[i] = 1
            if day.month == 9 and day.weekday() == 0 and day.day <= 7:
                flags[i] = 1
    return flags


def _lifecycle(age: np.ndarray, ramp: float, maturity: float, decay: float) -> np.ndarray:
    """Ramp-up -> plateau -> slow decline.  age in weeks since launch (>= 0)."""
    ramp_part = 1.0 - np.exp(-(age + 1.0) / ramp)
    launch_buzz = 1.0 + 0.35 * np.exp(-age / 3.0)  # initial novelty spike (trial purchases)
    decline = np.where(age > maturity, np.exp(-(age - maturity) / decay), 1.0)
    return ramp_part * launch_buzz * decline


def generate(cfg: SyntheticConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sales, products) in the canonical schema."""
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, periods=cfg.n_weeks, freq="W-SUN")
    holiday = _holiday_weeks(dates)
    woy = dates.isocalendar().week.to_numpy().astype(float)
    t_years = np.arange(cfg.n_weeks) / 52.0

    n_total = cfg.n_existing + cfg.n_test_launches
    cats = list(CATEGORIES)
    products = []
    for i in range(n_total):
        is_test = i >= cfg.n_existing
        cat = rng.choice(cats)
        brand = rng.choice(list(BRANDS))
        tier = rng.choice(list(BRAND_TIERS), p=[0.35, 0.45, 0.20])
        pack = rng.choice(list(PACK_SIZES), p=[0.3, 0.45, 0.25])
        line_ext = bool(rng.random() < 0.45)
        if is_test:
            lo, hi = cfg.test_launch_window
            launch_week = int(rng.integers(cfg.n_weeks - lo, cfg.n_weeks - hi))
        else:
            # many launched before the window (mature), the rest during the window
            launch_week = int(rng.integers(-150, cfg.n_weeks - 70))
        c = CATEGORIES[cat]
        list_price = round(c["price"] * BRAND_TIERS[tier][0] * PACK_SIZES[pack][0] * rng.uniform(0.9, 1.1), 2)
        level = (
            c["base"] * BRAND_TIERS[tier][1] * PACK_SIZES[pack][1] * BRANDS[brand]
            * (1.25 if line_ext else 1.0)
            * rng.lognormal(0.0, 0.25)          # idiosyncratic "product appeal" - not explained by attributes
        )
        products.append(dict(
            item_id=f"SKU_{i:04d}",
            category=cat, brand=brand, brand_tier=tier, pack_size=pack,
            is_line_extension=int(line_ext), list_price=list_price,
            launch_week=launch_week, is_test_launch=int(is_test),
            _level=level,
            _ramp=c["ramp"] * (0.6 if line_ext else 1.0) * rng.uniform(0.7, 1.3),
            _maturity=rng.uniform(100, 200), _decay=rng.uniform(150, 400),
        ))
    prod = pd.DataFrame(products)

    rows = []
    for p in (pd.Series(r) for r in prod.to_dict('records')):
        c = CATEGORIES[p.category]
        first = max(p.launch_week, 0)
        idx = np.arange(first, cfg.n_weeks)
        if len(idx) == 0:
            continue
        age = idx - p.launch_week
        # --- known-future covariates ------------------------------------------------
        promo = (rng.random(len(idx)) < cfg.promo_rate).astype(int)
        promo[age < 4] = (rng.random((age < 4).sum()) < 0.5).astype(int)  # launch promotions
        discount = np.where(promo == 1, rng.uniform(0.15, 0.30, len(idx)), 0.0)
        # occasional permanent price moves (list price revision)
        price_level = p.list_price * np.cumprod(np.where(rng.random(len(idx)) < 0.01, rng.uniform(0.95, 1.08, len(idx)), 1.0))
        price = np.round(price_level * (1 - discount), 2)
        # --- demand ---------------------------------------------------------------------
        season = 1.0 + c["amp"] * np.cos(2 * np.pi * (woy[idx] - c["peak"]) / 52.0)
        mu = (
            p['_level']
            * _lifecycle(age.astype(float), p['_ramp'], p['_maturity'], p['_decay'])
            * season
            * (price / p.list_price) ** c["elast"]
            * (1 + c["promo"] * promo)
            * (1 + c["hol"] * holiday[idx])
            * (1 + c["trend"] * t_years[idx])
        )
        r = 15.0
        y = rng.negative_binomial(r, r / (r + mu))
        rows.append(pd.DataFrame({
            ID: p.item_id, TS: dates[idx], TARGET: y.astype(float),
            "price": price, "promo": promo, "holiday": holiday[idx],
        }))
    sales = pd.concat(rows, ignore_index=True)

    prod[LAUNCH] = dates[0] + pd.to_timedelta(prod["launch_week"] * 7, unit="D")
    products_out = prod[[ID, LAUNCH, "category", "brand", "brand_tier", "pack_size",
                         "is_line_extension", "list_price", "is_test_launch"]].copy()
    return sales, products_out


if __name__ == "__main__":  # quick smoke run
    s, p = generate()
    print(s.head(), s.shape)
    print(p.head(), p.shape)
