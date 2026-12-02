"""Light statistical baselines.

Always benchmark a foundation model against something simple: if Chronos-2 can't beat
a seasonal naive / regression, something is wrong with the setup.  These baselines also
let the whole repo (tests, CI, demos) run on a laptop without torch or a GPU.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..data.schema import ID, TARGET, TS
from .base import DEFAULT_QUANTILES, ForecastModel, qcol


class SeasonalNaive(ForecastModel):
    """y_hat(t+h) = y(t+h-season) if enough history, else mean of the last `window` points."""

    name = "seasonal_naive"
    supports_covariates = False

    def __init__(self, season_length: int = 52, window: int = 8):
        self.season_length = season_length
        self.window = window

    def predict(self, context, horizon, future=None, covariates=None, quantiles=DEFAULT_QUANTILES):
        idx = self.future_index(context, horizon, future)
        out = []
        for item, g in context.sort_values([ID, TS]).groupby(ID):
            y = g[TARGET].to_numpy(float)
            h_rows = idx[idx[ID] == item]
            H = len(h_rows)
            if len(y) >= self.season_length + 1:
                base = np.array([y[len(y) - self.season_length + (h % self.season_length)] for h in range(H)])
                resid = y[self.season_length:] - y[:-self.season_length]
            else:
                base = np.full(H, y[-self.window:].mean())
                resid = y - pd.Series(y).rolling(self.window, min_periods=1).mean().shift(1).bfill().to_numpy()
            sd = np.nanstd(resid) if len(resid) > 1 else max(base.mean() * 0.3, 1.0)
            df = h_rows.copy()
            df["mean"] = base
            for q in quantiles:
                df[qcol(q)] = base + norm.ppf(q) * sd
            out.append(df)
        return self.finalize(pd.concat(out), quantiles)


class CovariateRegression(ForecastModel):
    """Per-series ridge regression on log1p(target):
        features = intercept + linear trend + Fourier(week of year) + covariates (+ 'analog_prior').
    Recent observations get more weight (exponential decay).
    A transparent "classical ML" reference for the covariate experiments.
    Falls back to a scaled-mean model when the history is too short to fit.
    """

    name = "covariate_regression"
    supports_covariates = True

    def __init__(self, alpha: float = 1.0, trend_alpha: float = 200.0, fourier_terms: int = 2,
                 min_obs: int = 12, decay: float = 1.0):
        self.alpha = alpha
        self.trend_alpha = trend_alpha   # heavy shrinkage: damped trend, avoids wild extrapolation
        self.decay = decay
        self.k = fourier_terms
        self.min_obs = min_obs

    def _design(self, ts: pd.Series, cov: pd.DataFrame, t0: pd.Timestamp) -> np.ndarray:
        ts = pd.to_datetime(ts)
        woy = ts.dt.isocalendar().week.to_numpy(float)
        trend = ((ts - t0).dt.days / 365.0).to_numpy(float)
        cols = [np.ones(len(ts)), trend]
        for j in range(1, self.k + 1):
            cols += [np.sin(2 * np.pi * j * woy / 52.0), np.cos(2 * np.pi * j * woy / 52.0)]
        for c in cov.columns:
            v = cov[c].to_numpy(float)
            if c in ("price", "analog_prior", "category_prior"):
                v = np.log1p(np.clip(v, 0, None))  # log-log -> elasticity
            cols.append(v)
        return np.column_stack(cols)

    def predict(self, context, horizon, future=None, covariates=None, quantiles=DEFAULT_QUANTILES):
        covs = list(covariates or [])
        if covs and future is None:
            raise ValueError("covariates requested but no `future` frame with known-future values given")
        idx = self.future_index(context, horizon, future)
        fut = idx.merge(future, on=[ID, TS], how="left") if covs else idx
        out = []
        for item, g in context.sort_values([ID, TS]).groupby(ID):
            f = fut[fut[ID] == item]
            y = np.log1p(g[TARGET].to_numpy(float))
            n_feat = 2 + 2 * self.k + len(covs)
            if len(y) >= max(self.min_obs, n_feat + 3):
                t0 = g[TS].iloc[-1]
                Xc = self._design(g[TS], g[covs], t0)
                Xf = self._design(f[TS], f[covs], t0)
                # recent-level feature handled via sample weights (recent weeks matter more)
                w = np.exp(np.linspace(-self.decay, 0, len(y)))
                pen = np.full(Xc.shape[1], self.alpha)
                pen[0], pen[1] = 0.0, self.trend_alpha      # no penalty on intercept, strong on trend
                A = Xc.T @ (Xc * w[:, None]) + np.diag(pen)
                beta = np.linalg.solve(A, Xc.T @ (w * y))
                resid = y - Xc @ beta
                mu = Xf @ beta
                sd = float(np.sqrt(np.average(resid**2, weights=w)))
            elif "analog_prior" in covs and len(y) > 0:
                # tiny history: calibrate the prior with a single multiplicative factor
                prior_c = g["analog_prior"].to_numpy(float)
                ratio = np.expm1(y).sum() / max(prior_c.sum(), 1e-6)
                ratio = np.clip(ratio, 0.2, 5.0)
                mu = np.log1p(f["analog_prior"].to_numpy(float) * ratio)
                sd = 0.35
            else:
                mu = np.full(len(f), y[-8:].mean() if len(y) else 0.0)
                sd = float(np.std(y)) if len(y) > 1 else 0.5
            df = f[[ID, TS]].copy()
            df["mean"] = np.expm1(mu + 0.5 * sd**2)  # log-normal mean correction
            for q in quantiles:
                df[qcol(q)] = np.expm1(mu + norm.ppf(q) * sd)
            out.append(df)
        return self.finalize(pd.concat(out), quantiles)
