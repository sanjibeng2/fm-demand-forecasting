"""Model registry.  `get_model("chronos2")` etc.

Foundation models are imported lazily so the package works without torch installed.
"""
from __future__ import annotations

from .base import DEFAULT_QUANTILES, ForecastModel, qcol
from .baselines import CovariateRegression, SeasonalNaive


def get_model(name: str, **kwargs) -> ForecastModel:
    name = name.lower()
    if name == "seasonal_naive":
        return SeasonalNaive(**kwargs)
    if name in ("covariate_regression", "baseline"):
        return CovariateRegression(**kwargs)
    if name == "chronos2":
        from .chronos2 import Chronos2Model
        return Chronos2Model(**kwargs)
    if name in ("chronos2_xlearn", "chronos2-xlearn"):
        from .chronos2 import Chronos2Model
        return Chronos2Model(cross_learning=True, **kwargs)
    if name in ("timesfm2.5", "timesfm25"):
        from .timesfm_model import TimesFM25Model
        return TimesFM25Model(**kwargs)
    if name == "timesfm3":
        from .timesfm_model import TimesFM3Model
        return TimesFM3Model(**kwargs)
    raise ValueError(f"unknown model '{name}'")


AVAILABLE = ["seasonal_naive", "covariate_regression", "chronos2", "chronos2_xlearn", "timesfm2.5", "timesfm3"]

__all__ = ["ForecastModel", "get_model", "qcol", "DEFAULT_QUANTILES", "AVAILABLE",
           "SeasonalNaive", "CovariateRegression"]
