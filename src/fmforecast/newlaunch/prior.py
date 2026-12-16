"""Attribute-based launch prior = "how big" x "what shape".

1. Level model:   gradient-boosted quantile regression  log(level) ~ product attributes
                  (category, brand, tier, pack, price, line-extension flag, launch month ...)
2. Shape model:   k nearest analog products in attribute space (same category by default),
                  distance-weighted.
3. Uncertainty:   Monte-Carlo - sample a level from the log-normal implied by the
                  q10/q50/q90 level predictions, sample an analog's shape by weight,
                  multiply.  Quantiles of the simulated paths give the prediction interval.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..data.schema import ID, LAUNCH

Z90 = 1.2815515655446004


def add_launch_season(products: pd.DataFrame) -> pd.DataFrame:
    out = products.copy()
    m = pd.to_datetime(out[LAUNCH]).dt.month
    out["launch_month_sin"] = np.sin(2 * np.pi * m / 12)
    out["launch_month_cos"] = np.cos(2 * np.pi * m / 12)
    return out


class AnalogPrior:
    def __init__(
        self,
        cat_cols: Sequence[str],
        num_cols: Sequence[str],
        k: int = 10,
        level_window: int = 13,
        match_on: Sequence[str] = ("category",),
        n_samples: int = 1000,
        seed: int = 0,
    ):
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols) + ["launch_month_sin", "launch_month_cos"]
        self.k = k
        self.level_window = level_window
        self.match_on = [c for c in match_on]
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ fit
    def fit(self, products: pd.DataFrame, curves: pd.DataFrame) -> "AnalogPrior":
        if len(curves) < 10:
            raise ValueError(f"only {len(curves)} launch curves in the pool - need more history")
        P = add_launch_season(products).set_index(ID).loc[curves.index]
        level = curves.iloc[:, : self.level_window].mean(axis=1).clip(lower=1e-6)
        self.shapes = curves.div(level, axis=0).to_numpy()
        self.max_age = curves.shape[1]
        self.pool = P.reset_index()

        self.encoder = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.cat_cols),
            ("num", StandardScaler(), self.num_cols),
        ])
        X = self.encoder.fit_transform(P)
        self.X_pool = X
        y = np.log(level.to_numpy())
        params = dict(max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=max(3, len(y) // 30))
        self.level_models = {
            q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **params).fit(X, y)
            for q in (0.1, 0.5, 0.9)
        }
        self.resid_sd = float(np.std(y - self.level_models[0.5].predict(X)))
        return self

    # -------------------------------------------------------------- analogs
    def analogs(self, new_products: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each new product: (indices into pool, weights)."""
        Xn = self.encoder.transform(add_launch_season(new_products))
        out = []
        for r, (_, row) in enumerate(new_products.iterrows()):
            mask = np.ones(len(self.pool), dtype=bool)
            for c in self.match_on:
                mask &= (self.pool[c].astype(str) == str(row[c])).to_numpy()
            if mask.sum() < 3:  # not enough same-category analogs -> use everything
                mask[:] = True
            cand = np.where(mask)[0]
            k = min(self.k, len(cand))
            nn = NearestNeighbors(n_neighbors=k).fit(self.X_pool[cand])
            dist, ind = nn.kneighbors(Xn[r : r + 1])
            w = 1.0 / (dist[0] + 1e-3)
            out.append((cand[ind[0]], w / w.sum()))
        return out

    # ---------------------------------------------------------------- sample
    def sample(self, new_products: pd.DataFrame) -> dict[str, np.ndarray]:
        """Monte-Carlo paths, shape (n_samples, max_age), per new product."""
        Xn = self.encoder.transform(add_launch_season(new_products))
        q = {k: m.predict(Xn) for k, m in self.level_models.items()}
        lo, mid, hi = np.minimum(q[0.1], q[0.5]), q[0.5], np.maximum(q[0.9], q[0.5])
        sigma = np.maximum((hi - lo) / (2 * Z90), 0.5 * self.resid_sd)
        paths = {}
        for r, (idx, w) in enumerate(self.analogs(new_products)):
            lvl = np.exp(self.rng.normal(mid[r], sigma[r], self.n_samples))
            pick = self.rng.choice(idx, size=self.n_samples, p=w)
            paths[str(new_products.iloc[r][ID])] = lvl[:, None] * self.shapes[pick]
        return paths

    @staticmethod
    def at_ages(paths: np.ndarray, ages: np.ndarray) -> np.ndarray:
        return paths[:, np.clip(ages, 0, paths.shape[1] - 1)]
