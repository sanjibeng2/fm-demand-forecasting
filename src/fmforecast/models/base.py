"""Common interface for every forecaster (foundation model or baseline).

All models take the canonical long frames and return:

    item_id | timestamp | mean | q0.1 | q0.5 | q0.9 ...

so pipelines, metrics and plots never care which model produced the numbers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd

from ..data.schema import ID, TARGET, TS, infer_freq

DEFAULT_QUANTILES = (0.1, 0.5, 0.9)


def qcol(q: float) -> str:
    return f"q{q:g}"


class ForecastModel(ABC):
    name: str = "base"
    supports_covariates: bool = False

    @abstractmethod
    def predict(
        self,
        context: pd.DataFrame,
        horizon: int,
        future: pd.DataFrame | None = None,
        covariates: Sequence[str] | None = None,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
    ) -> pd.DataFrame:
        """Forecast `horizon` steps after the last timestamp of every item in `context`.

        context    : item_id, timestamp, target [+ covariates]
        future     : item_id, timestamp [+ covariates] for the forecast horizon.
                     Required when covariates are used (known-future values).
        covariates : names of covariate columns to use. None / [] = univariate.
        """

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def future_index(context: pd.DataFrame, horizon: int, future: pd.DataFrame | None) -> pd.DataFrame:
        """(item_id, timestamp) rows to forecast. Uses `future` if given, else extends the grid."""
        if future is not None and len(future):
            idx = future[[ID, TS]].sort_values([ID, TS])
            return idx.groupby(ID).head(horizon).reset_index(drop=True)
        step = infer_freq(context)
        last = context.groupby(ID)[TS].max()
        rows = [(i, t + step * (h + 1)) for i, t in last.items() for h in range(horizon)]
        return pd.DataFrame(rows, columns=[ID, TS])

    @staticmethod
    def finalize(df: pd.DataFrame, quantiles: Sequence[float], non_negative: bool = True) -> pd.DataFrame:
        cols = ["mean"] + [qcol(q) for q in quantiles]
        if non_negative:
            df[cols] = df[cols].clip(lower=0)
        # enforce monotone quantiles
        qs = [qcol(q) for q in sorted(quantiles)]
        df[qs] = np.sort(df[qs].to_numpy(), axis=1)
        return df[[ID, TS] + cols].reset_index(drop=True)


def series_dict(context: pd.DataFrame) -> dict[str, np.ndarray]:
    return {k: g[TARGET].to_numpy(dtype=float) for k, g in context.sort_values([ID, TS]).groupby(ID)}
