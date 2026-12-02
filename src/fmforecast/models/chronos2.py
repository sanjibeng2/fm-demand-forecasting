"""Chronos-2 (Amazon) wrapper - the primary foundation model of this project.

Why Chronos-2:
  * Apache-2.0 weights (commercial use OK), 120M params, runs on CPU or GPU
  * zero-shot, no training
  * native covariates: past-only AND known-future, numeric AND categorical
  * group attention / "cross-learning": series in the same batch can inform each other,
    which is exactly what helps short-history new products

Install:  pip install "chronos-forecasting>=2.0"
Docs:     https://github.com/amazon-science/chronos-forecasting

Covariate semantics in `predict_df`:
  * a column present in `context` AND `future`  -> known-future covariate (price plan, promo, holiday)
  * a column present only in `context`          -> past-only covariate (e.g. competitor sales)
"""
from __future__ import annotations

import inspect
from typing import Sequence

import pandas as pd

from ..data.schema import ID, TARGET, TS
from .base import DEFAULT_QUANTILES, ForecastModel, qcol


class Chronos2Model(ForecastModel):
    supports_covariates = True

    def __init__(
        self,
        model_id: str = "amazon/chronos-2",
        device: str | None = None,
        cross_learning: bool = False,
        batch_size: int = 256,
        past_only_covariates: Sequence[str] = (),
    ):
        try:
            import torch
            from chronos import BaseChronosPipeline
        except ImportError as e:  # pragma: no cover
            raise ImportError('Chronos-2 needs: pip install "chronos-forecasting>=2.0"') from e
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
        self.cross_learning = cross_learning
        self.batch_size = batch_size
        self.past_only = list(past_only_covariates)
        self.name = "chronos2" + ("_xlearn" if cross_learning else "")
        self._sig = inspect.signature(self.pipeline.predict_df).parameters

    def predict(self, context, horizon, future=None, covariates=None, quantiles=DEFAULT_QUANTILES):
        covs = list(covariates or [])
        known = [c for c in covs if c not in self.past_only]
        ctx = context[[ID, TS, TARGET] + covs].copy()
        fut = None
        if known:
            if future is None:
                raise ValueError("known-future covariates need a `future` frame")
            fut = self.future_index(context, horizon, future).merge(future[[ID, TS] + known], on=[ID, TS], how="left")
        kwargs = dict(
            prediction_length=horizon,
            quantile_levels=list(quantiles),
            id_column=ID,
            timestamp_column=TS,
            target=TARGET,
        )
        # optional args - only pass if this chronos version supports them
        if "cross_learning" in self._sig:
            kwargs["cross_learning"] = self.cross_learning
        if "batch_size" in self._sig:
            kwargs["batch_size"] = self.batch_size
        pred = self.pipeline.predict_df(ctx, future_df=fut, **kwargs)

        rename = {"predictions": "mean"}
        for q in quantiles:
            for cand in (str(q), q, f"{q:g}"):
                if cand in pred.columns:
                    rename[cand] = qcol(q)
        pred = pred.rename(columns=rename)
        if "mean" not in pred.columns:  # fall back to the median
            pred["mean"] = pred[qcol(0.5)]
        pred[TS] = pd.to_datetime(pred[TS])
        pred[ID] = pred[ID].astype(str)
        return self.finalize(pred, quantiles)
