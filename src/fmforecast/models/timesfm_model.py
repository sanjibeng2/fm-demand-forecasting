"""TimesFM (Google) wrappers - an alternative foundation model.

Two versions are supported:

* TimesFM 2.5 (200M)  `pip install "timesfm[torch,xreg]"`
    - univariate zero-shot model; covariates via **XReg**: an in-context ridge regression
      on the covariates combined with the TimesFM forecast ("xreg + timesfm" / "timesfm + xreg").
* TimesFM 3.0         - native past-only / past+future covariates.
    !!! The 3.0 pretrained weights are released under a NON-COMMERCIAL licence. Check the
    licence before using it for business forecasting (commercial use is via Google Cloud).

The library APIs move fast - if a call fails, check the README at
https://github.com/google-research/timesfm and adapt `_forecast_*` below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.schema import ID, TARGET, TS
from .base import DEFAULT_QUANTILES, ForecastModel, qcol

# TimesFM quantile heads output deciles 0.1 ... 0.9
_DECILES = np.round(np.arange(0.1, 1.0, 0.1), 1)


def _decile_index(q: float) -> int:
    return int(np.argmin(np.abs(_DECILES - q)))


class TimesFM25Model(ForecastModel):
    name = "timesfm2.5"
    supports_covariates = True

    def __init__(self, model_id: str = "google/timesfm-2.5-200m-pytorch", max_context: int = 1024,
                 max_horizon: int = 256, xreg_mode: str = "xreg + timesfm"):
        try:
            import timesfm
        except ImportError as e:  # pragma: no cover
            raise ImportError('TimesFM needs: pip install "timesfm[torch,xreg]"') from e
        self.tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_id)
        self.tfm.compile(timesfm.ForecastConfig(
            max_context=max_context, max_horizon=max_horizon,
            normalize_inputs=True, use_continuous_quantile_head=True,
            force_flip_invariance=True, infer_is_positive=True,
            fix_quantile_crossing=True, return_backcast=True,  # backcast is needed by XReg
        ))
        self.xreg_mode = xreg_mode

    def predict(self, context, horizon, future=None, covariates=None, quantiles=DEFAULT_QUANTILES):
        covs = list(covariates or [])
        idx = self.future_index(context, horizon, future)
        ctx = context.sort_values([ID, TS])
        items = list(ctx[ID].unique())
        inputs = [ctx.loc[ctx[ID] == i, TARGET].to_numpy(np.float32) for i in items]
        if covs:
            fut = idx.merge(future, on=[ID, TS], how="left")
            dyn = {c: [np.concatenate([ctx.loc[ctx[ID] == i, c].to_numpy(float),
                                       fut.loc[fut[ID] == i, c].to_numpy(float)]) for i in items] for c in covs}
            point, quant = self.tfm.forecast_with_covariates(
                inputs=inputs, dynamic_numerical_covariates=dyn, xreg_mode=self.xreg_mode,
            )
        else:
            point, quant = self.tfm.forecast(horizon=horizon, inputs=inputs)
        out = []
        for k, item in enumerate(items):
            p = np.asarray(point[k])[:horizon]
            qarr = np.asarray(quant[k])[:horizon]  # (H, 10): [mean, q0.1, ..., q0.9]
            df = idx[idx[ID] == item].head(horizon).copy()
            df["mean"] = p[: len(df)]
            for q in quantiles:
                df[qcol(q)] = qarr[: len(df), 1 + _decile_index(q)]
            out.append(df)
        return self.finalize(pd.concat(out), quantiles)


class TimesFM3Model(ForecastModel):
    """TimesFM 3.0 - NON-COMMERCIAL weights. Native covariates."""

    name = "timesfm3"
    supports_covariates = True

    def __init__(self, checkpoint: str = "google/timesfm-3.0-pytorch", device: str | None = None, batch_size: int = 32):
        try:
            import torch
            from timesfm3 import ModelConfig, TimesFM3Evaluator
        except ImportError as e:  # pragma: no cover
            raise ImportError("TimesFM 3.0 needs: pip install 'timesfm[torch]' (latest)") from e
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TimesFM3Evaluator(ModelConfig(checkpoint_path=checkpoint, per_core_batch_size=batch_size, device=device))

    def predict(self, context, horizon, future=None, covariates=None, quantiles=DEFAULT_QUANTILES):
        covs = list(covariates or [])
        idx = self.future_index(context, horizon, future)
        ctx = context.sort_values([ID, TS])
        items = list(ctx[ID].unique())
        fut = idx.merge(future, on=[ID, TS], how="left") if covs else None
        contexts, pf_covs = [], []
        for i in items:
            y = ctx.loc[ctx[ID] == i, TARGET].to_numpy(np.float32)
            if covs:
                contexts.append(y[None, :])
                pf_covs.append(np.stack([
                    np.concatenate([ctx.loc[ctx[ID] == i, c].to_numpy(np.float32),
                                    fut.loc[fut[ID] == i, c].to_numpy(np.float32)]) for c in covs
                ]))
            else:
                contexts.append(y)
        kw = dict(horizon=horizon, return_quantiles=True)
        if covs:
            kw["past_future_covariates"] = pf_covs
        outputs = list(self.model.predict_batch(contexts, **kw))
        out = []
        for item, o in zip(items, outputs):
            f = np.asarray(o.forecast).reshape(-1)[:horizon]
            qarr = np.asarray(o.quantiles).reshape(-1, len(_DECILES))[:horizon]
            df = idx[idx[ID] == item].head(horizon).copy()
            df["mean"] = f[: len(df)]
            for q in quantiles:
                df[qcol(q)] = qarr[: len(df), _decile_index(q)]
            out.append(df)
        return self.finalize(pd.concat(out), quantiles)
