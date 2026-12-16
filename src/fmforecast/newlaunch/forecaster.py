"""Module 2 - forecasting NEW products (no or little sales history).

Two regimes, one class:

  n_history == 0   (pre-launch / launch week)
      method="analog"          forecast = level(attributes) x shape(analogs)
      method="category_share"  forecast = FM forecast of the *category* total (long history,
                                          covariates, seasonality)  x  predicted share curve
                                          (share level from attributes, share shape from analogs)
                                -> the foundation model contributes seasonality / promo / holiday
                                   dynamics even though the product itself has no history.

  n_history >= 1   (first weeks after launch)
      The FM gets the product's short history PLUS the analog prior as a known-future
      covariate ("analog_prior").  It calibrates the prior to what has actually been
      observed (e.g. the launch is running 30% above the analogs) and adds the effects of
      the product's own planned price / promo covariates.  With Chronos-2 cross-learning
      all new products in a batch also share information with each other.
      Final = w * FM + (1 - w) * prior,   w = n / (n + blend_k)   (shrinkage toward the prior)

As history accumulates (roughly > 26-52 periods) the product graduates to the
`existing` module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from ..data.schema import ID, LAUNCH, TARGET, TS, age_in_periods, infer_freq
from ..models.base import DEFAULT_QUANTILES, ForecastModel, qcol
from .curves import category_totals, launch_curves
from .prior import AnalogPrior


@dataclass
class NewLaunchConfig:
    horizon: int = 13
    max_age: int = 26                  # length of launch curves kept (must cover max n_history + horizon)
    level_window: int = 8              # periods used to define a launch "level"
    k: int = 10                        # analogs per product
    blend_k: float = 4.0               # FM weight = n/(n+blend_k); 0 => pure FM once history exists
    cat_cols: Sequence[str] = ("category", "brand", "brand_tier", "pack_size")
    num_cols: Sequence[str] = ("list_price", "is_line_extension")
    match_on: Sequence[str] = ("category",)
    category_col: str = "category"
    category_covariates: Sequence[str] = ("holiday",)   # covariates common to a whole category
    quantiles: Sequence[float] = field(default_factory=lambda: list(DEFAULT_QUANTILES))
    n_samples: int = 1000
    seed: int = 0


class NewProductForecaster:
    def __init__(self, fm_model: ForecastModel | None, cfg: NewLaunchConfig | None = None,
                 method: str = "analog", covariates: Sequence[str] = ()):
        if method not in ("analog", "category_share"):
            raise ValueError("method must be 'analog' or 'category_share'")
        if method == "category_share" and fm_model is None:
            raise ValueError("category_share needs a forecasting model for the category totals")
        self.fm = fm_model
        self.cfg = cfg or NewLaunchConfig()
        self.method = method
        self.covariates = list(covariates)

    # ------------------------------------------------------------------ fit
    def fit(self, sales: pd.DataFrame, products: pd.DataFrame, cutoff: pd.Timestamp,
            exclude: set[str] | None = None) -> "NewProductForecaster":
        """Learn launch curves from products launched before `cutoff` (data <= cutoff only)."""
        c = self.cfg
        self.step = infer_freq(sales)
        self.sales = sales
        self.products = products
        value = "share" if self.method == "category_share" else "volume"
        curves = launch_curves(sales, products, cutoff, c.max_age, self.step, value, c.category_col, exclude)
        self.n_pool = len(curves)
        self.prior = AnalogPrior(c.cat_cols, c.num_cols, c.k, c.level_window, c.match_on, c.n_samples, c.seed)
        self.prior.fit(products, curves)
        self._cat_cache: dict = {}
        return self

    @classmethod
    def from_prior(cls, prior: AnalogPrior, fm_model: ForecastModel | None, cfg: NewLaunchConfig,
                   step: pd.Timedelta, covariates: Sequence[str] = ()) -> "NewProductForecaster":
        """Re-create an 'analog' forecaster from a prior fitted earlier (used when serving)."""
        obj = cls(fm_model, cfg, "analog", covariates)
        obj.prior, obj.step, obj.n_pool, obj._cat_cache = prior, step, len(prior.shapes), {}
        return obj

    # ------------------------------------------------- category-level helper
    def _category_level(self, category: str, cutoff: pd.Timestamp, timestamps: pd.Series,
                        future_rows: pd.DataFrame) -> pd.Series:
        """Category total at given timestamps: actuals for t <= cutoff, FM forecast for t > cutoff."""
        c = self.cfg
        origin = min(cutoff, self.sales[TS].max())   # can't use data beyond what exists
        n_steps = max(1, int(np.ceil((pd.to_datetime(timestamps).max() - origin) / self.step)))
        key = (category, origin, n_steps)
        if key not in self._cat_cache:
            cutoff = origin
            hist_sales = self.sales[self.sales[TS] <= cutoff]
            tot = category_totals(hist_sales, self.products, c.category_col)
            tot = tot[tot[c.category_col] == category]
            covs = [v for v in c.category_covariates if v in self.sales.columns]
            cal = self.sales.groupby(TS)[covs].first().reset_index() if covs else None
            ctx = tot.rename(columns={"category_total": TARGET, c.category_col: ID})
            if cal is not None:
                ctx = ctx.merge(cal, on=TS, how="left")
            fut_ts = pd.date_range(cutoff + self.step, periods=n_steps, freq=self.step)
            fut = pd.DataFrame({ID: category, TS: fut_ts})
            if covs:
                # calendar covariates are known in advance; take them from the data/plan
                fut = fut.merge(cal, on=TS, how="left")
                for v in covs:
                    if fut[v].isna().any() and v in future_rows.columns:
                        fut = fut.drop(columns=v).merge(future_rows.groupby(TS)[v].first().reset_index(), on=TS, how="left")
                    fut[v] = fut[v].fillna(0)
            pred = self.fm.predict(ctx, n_steps, future=fut, covariates=covs, quantiles=c.quantiles)
            actual = ctx.set_index(TS)[TARGET]
            self._cat_cache[key] = pd.concat([actual, pred.set_index(TS)["mean"]])
        lvl = self._cat_cache[key]
        return lvl.reindex(pd.to_datetime(timestamps)).ffill().bfill().fillna(0.0)

    # --------------------------------------------------------------- predict
    def predict(self, history: pd.DataFrame, future: pd.DataFrame, new_products: pd.DataFrame) -> pd.DataFrame:
        """
        history      : sales rows of the new products observed so far (may be empty / missing items)
        future       : item_id, timestamp [+ covariates] rows to forecast (known-future values)
        new_products : attribute rows (incl. launch_date) for the products to forecast
        """
        c = self.cfg
        qs = list(c.quantiles)
        new_products = new_products.drop_duplicates(ID).reset_index(drop=True)
        paths = self.prior.sample(new_products)
        launch = new_products.set_index(ID)[LAUNCH]
        cat_of = new_products.set_index(ID)[c.category_col]

        prior_rows, hist_rows = [], []
        for item, fut in future.sort_values([ID, TS]).groupby(ID):
            hist = history[history[ID] == item].sort_values(TS) if len(history) else history
            n = len(hist)
            cutoff = hist[TS].max() if n else fut[TS].min() - self.step
            rows = pd.concat([hist.assign(_part="hist"), fut.assign(_part="fut")], ignore_index=True)
            ages = age_in_periods(rows[TS], pd.Series(launch[item], index=rows.index), self.step).to_numpy()
            sims = AnalogPrior.at_ages(paths[item], ages)            # (S, rows)
            if self.method == "category_share":
                lvl = self._category_level(cat_of[item], cutoff, rows[TS], fut).to_numpy()
                sims = sims * lvl[None, :]
            rows["analog_prior"] = sims.mean(axis=0)
            for q in qs:
                rows[f"prior_{qcol(q)}"] = np.quantile(sims, q, axis=0)
            rows["n_history"] = n
            prior_rows.append(rows)
        allrows = pd.concat(prior_rows, ignore_index=True)

        fut_rows = allrows[allrows["_part"] == "fut"].copy()
        out = fut_rows[[ID, TS, "n_history"]].copy()
        out["mean"] = fut_rows["analog_prior"].to_numpy()
        for q in qs:
            out[qcol(q)] = fut_rows[f"prior_{qcol(q)}"].to_numpy()
        out["component"] = f"prior[{self.method}]"

        # ---- short-history items: let the foundation model calibrate the prior ----------------
        with_hist = out.loc[out["n_history"] > 0, ID].unique()
        if self.fm is not None and len(with_hist):
            h_rows = allrows[(allrows["_part"] == "hist") & allrows[ID].isin(with_hist)]
            f_rows = fut_rows[fut_rows[ID].isin(with_hist)]
            covs = self.covariates + ["analog_prior"]
            ctx = h_rows[[ID, TS, TARGET] + covs]
            fut = f_rows[[ID, TS] + covs]
            H = int(f_rows.groupby(ID).size().max())
            fm_pred = self.fm.predict(ctx, H, future=fut, covariates=covs, quantiles=qs)
            m = out.merge(fm_pred, on=[ID, TS], how="left", suffixes=("", "_fm"))
            has = m["mean_fm"].notna() & (m["n_history"] > 0)
            w = (m["n_history"] / (m["n_history"] + c.blend_k)).where(has, 0.0) if c.blend_k > 0 else has.astype(float)
            for col in ["mean"] + [qcol(q) for q in qs]:
                m[col] = np.where(has, w * m[f"{col}_fm"] + (1 - w) * m[col], m[col])
            m.loc[has, "component"] = f"prior[{self.method}] + {self.fm.name}(history)"
            out = m[out.columns]
        return out.reset_index(drop=True)


def category_average_benchmark(sales, products, cutoff, future, new_products, max_age, category_col="category"):
    """Naive cold-start benchmark: average launch curve of all earlier launches in the same category."""
    step = infer_freq(sales)
    curves = launch_curves(sales, products, cutoff, max_age, step, "volume", category_col)
    cats = products.set_index(ID).loc[curves.index, category_col]
    avg = curves.groupby(cats).mean()
    f = future[[ID, TS]].merge(new_products[[ID, LAUNCH, category_col]], on=ID)
    f["age"] = age_in_periods(f[TS], f[LAUNCH], step).clip(0, max_age - 1)
    f["mean"] = [avg.loc[c].iloc[a] if c in avg.index else curves.mean().iloc[a] for c, a in zip(f[category_col], f["age"])]
    return f[[ID, TS, "mean"]]
