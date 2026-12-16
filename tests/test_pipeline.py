"""Fast end-to-end tests. Run with:  pytest -q
They use the light baselines (no torch / no downloads) plus a fake Chronos pipeline
to check the wrapper glue code.
"""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from fmforecast.data.schema import ID, TARGET, TS, split_window
from fmforecast.data.synthetic import SyntheticConfig, generate
from fmforecast.existing import ExistingConfig, run_backtest, summarize
from fmforecast.models import get_model
from fmforecast.newlaunch import NewLaunchConfig, NewProductForecaster, run_launch_backtest
from fmforecast.router import forecast_portfolio


@pytest.fixture(scope="module")
def data():
    return generate(SyntheticConfig(n_existing=120, n_test_launches=15, n_weeks=180, seed=1))


def test_synthetic_schema(data):
    sales, products = data
    assert {ID, TS, TARGET, "price", "promo", "holiday"} <= set(sales.columns)
    assert not sales.duplicated([ID, TS]).any()
    assert (sales[TARGET] >= 0).all()
    assert products["is_test_launch"].sum() == 15


def test_split_window_no_leakage(data):
    sales, _ = data
    cutoff = sales[TS].max() - pd.Timedelta(weeks=13)
    ctx, fut, act = split_window(sales, cutoff, 13, ["price", "promo"])
    assert ctx[TS].max() <= cutoff < fut[TS].min()
    assert TARGET not in fut.columns


def test_existing_backtest_covariates_help(data):
    sales, _ = data
    m = get_model("covariate_regression")
    fc = run_backtest(sales, {"uni": (m, []), "cov": (m, ["price", "promo", "holiday"])},
                      ExistingConfig(n_windows=2), max_items=40)
    t = summarize(fc).set_index("model")
    assert t.loc["cov", "WAPE"] < t.loc["uni", "WAPE"]  # promo/price effects are real in the data
    assert {"q0.1", "q0.5", "q0.9"} <= set(fc.columns)


def test_new_launch_backtest(data):
    sales, products = data
    cfg = NewLaunchConfig(horizon=8, max_age=17, n_samples=300)
    fc, table = run_launch_backtest(sales, products, get_model("covariate_regression"), cfg,
                                    n_history_list=(0, 4), covariates=["price", "promo", "holiday"])
    t = table.set_index(["n_history", "method"])["WAPE"]
    # attribute/analog prior should beat the naive category-average launch curve
    assert t.loc[(0, "prior[analog]")] < t.loc[(0, "benchmark: category avg curve")]
    assert (fc["mean"] >= 0).all()


def test_router(data):
    sales, products = data
    end = sales[TS].max() - pd.Timedelta(weeks=8)
    hist = sales[sales[TS] <= end]
    plan = sales[sales[TS] > end].drop(columns=[TARGET])
    fc = forecast_portfolio(hist, products, plan, get_model("covariate_regression"), 8,
                            ["price", "promo", "holiday"], min_history=26,
                            launch_cfg=NewLaunchConfig(horizon=8, max_age=35, n_samples=200))
    assert set(fc["module"]) <= {"existing", "new_launch"}
    assert fc.groupby(ID).size().max() <= 8


def test_chronos_wrapper_with_fake_pipeline(monkeypatch, data):
    """Checks the Chronos-2 glue (column mapping, covariate routing) without downloading weights."""
    captured = {}

    class FakePipe:
        def predict_df(self, df, future_df=None, prediction_length=1, quantile_levels=(0.5,), id_column="id",
                       timestamp_column="timestamp", target="target", cross_learning=False, batch_size=256):
            captured.update(future=future_df, ctx=df, cross_learning=cross_learning)
            rows = []
            for k, g in (future_df.groupby(id_column) if future_df is not None else df.groupby(id_column)):
                ts = g[timestamp_column].tolist()[:prediction_length]
                for t in ts:
                    r = {id_column: k, timestamp_column: t, "target_name": target, "predictions": 10.0}
                    r.update({str(q): 10.0 + (q - 0.5) * 4 for q in quantile_levels})
                    rows.append(r)
            return pd.DataFrame(rows)

    fake_chronos = types.ModuleType("chronos")
    fake_chronos.BaseChronosPipeline = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakePipe())
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "chronos", fake_chronos)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    sales, _ = data
    cutoff = sales[TS].max() - pd.Timedelta(weeks=4)
    ctx, fut, _ = split_window(sales, cutoff, 4, ["price", "promo"])
    items = ctx[ID].unique()[:3]
    ctx, fut = ctx[ctx[ID].isin(items)], fut[fut[ID].isin(items)]
    model = get_model("chronos2_xlearn")
    out = model.predict(ctx, 4, future=fut, covariates=["price", "promo"])
    assert list(out.columns) == [ID, TS, "mean", "q0.1", "q0.5", "q0.9"]
    assert captured["cross_learning"] is True
    assert set(captured["future"].columns) == {ID, TS, "price", "promo"}
    assert np.allclose(out["q0.1"], 8.4) and len(out) == 12
