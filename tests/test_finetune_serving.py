"""Fine-tuning + serving glue, tested with a fake Chronos-2 pipeline (no torch, no downloads)."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fmforecast.data.schema import ID, LAUNCH, TS
from fmforecast.data.synthetic import SyntheticConfig, generate
from fmforecast.newlaunch import NewLaunchConfig
from fmforecast.newlaunch.finetune import FinetuneConfig, launch_episodes, prepare_finetune_data
from fmforecast.pipeline_steps import step_evaluate, step_finetune, step_forecast
from fmforecast.serving import ForecastService

FIT_CALLS = []


class FakePipe:
    def __init__(self, path=None):
        self.path = path

    @classmethod
    def from_pretrained(cls, path, **kw):
        return cls(path)

    def fit(self, inputs, prediction_length, validation_inputs=None, finetune_mode="full", learning_rate=1e-6,
            num_steps=1000, batch_size=256, context_length=None, min_past=None, output_dir=None):
        keys = None
        for d in inputs:  # same checks Chronos-2 does on the dict format
            assert d["target"].ndim == 1 and len(d["target"]) >= min_past + prediction_length
            for k, v in d["past_covariates"].items():
                assert len(v) == len(d["target"]), k
            assert set(d["future_covariates"]) <= set(d["past_covariates"])
            keys = keys or set(d["past_covariates"])
            assert set(d["past_covariates"]) == keys  # same schema for all series
        FIT_CALLS.append(dict(n=len(inputs), keys=keys, mode=finetune_mode, steps=num_steps))
        return FakePipe("finetuned")

    def save_pretrained(self, d):
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / "config.json").write_text(json.dumps({"fake": self.path}))

    def predict_df(self, df, future_df=None, prediction_length=1, quantile_levels=(0.5,), id_column="item_id",
                   timestamp_column="timestamp", target="target", cross_learning=False, batch_size=256):
        rows = []
        if future_df is None:  # univariate call: extend each series by prediction_length weeks
            last = df.groupby(id_column)[timestamp_column].max()
            future_df = pd.DataFrame([(k, t + pd.Timedelta(weeks=h + 1)) for k, t in last.items()
                                      for h in range(prediction_length)], columns=[id_column, timestamp_column])
        for k, g in future_df.groupby(id_column):
            last = df.loc[df[id_column] == k, target].tail(4).mean()
            prior = g["analog_prior"].to_numpy() if "analog_prior" in g else None
            for j, t in enumerate(g[timestamp_column].tolist()[:prediction_length]):
                base = prior[j] if prior is not None else last
                r = {id_column: k, timestamp_column: t, "predictions": base}
                r.update({str(q): base * (0.6 + 0.8 * q) for q in quantile_levels})
                rows.append(r)
        return pd.DataFrame(rows)


@pytest.fixture
def fake_chronos(monkeypatch):
    chronos = types.ModuleType("chronos")
    chronos.BaseChronosPipeline = FakePipe
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "chronos", chronos)
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    sales, products = generate(SyntheticConfig(n_existing=220, n_test_launches=20, n_weeks=200, seed=3))
    d = tmp_path_factory.mktemp("data")
    end = sales[TS].max() - pd.Timedelta(weeks=13)
    sales[sales[TS] <= end].to_csv(d / "sales.csv", index=False)
    sales[sales[TS] > end].drop(columns=["target"]).to_csv(d / "future_plan.csv", index=False)
    sales[sales[TS] > end][[ID, TS, "target"]].to_csv(d / "future_actuals.csv", index=False)
    products.to_csv(d / "products.csv", index=False)
    return d


def test_launch_episodes_no_leakage(data_dir):
    sales = pd.read_csv(data_dir / "sales.csv", parse_dates=[TS])
    products = pd.read_csv(data_dir / "products.csv", parse_dates=[LAUNCH])
    step = pd.Timedelta(days=7)
    test = set(products.loc[products.is_test_launch == 1, ID])
    cutoff = products.loc[products[ID].isin(test), LAUNCH].min() - step
    eps = launch_episodes(sales, products, cutoff, 40, step, exclude=test)
    assert eps and not (set(eps) & test)
    assert all(e[TS].max() <= cutoff and len(e) == 40 and e["age"].iloc[0] == 0 for e in eps.values())
    cfg = FinetuneConfig(max_age=40)
    train, val, prior = prepare_finetune_data(sales, products, cutoff, step, cfg, NewLaunchConfig(n_samples=100),
                                              exclude=test)
    assert not set(train) & set(val)
    assert all(len(prior[k]) == 40 and np.all(prior[k] >= 0) for k in train)


def test_finetune_bundle_evaluate_forecast(fake_chronos, data_dir, tmp_path):
    FIT_CALLS.clear()
    bundle = step_finetune(data_dir, tmp_path / "bundle", "chronos2", FinetuneConfig(num_steps=5), horizon=13)
    assert FIT_CALLS and FIT_CALLS[0]["keys"] == {"price", "promo", "holiday", "analog_prior"}
    cfg = json.loads((bundle / "config.json").read_text())
    assert cfg["launch_model_dir"] == "chronos2_launch_ft" and (bundle / "chronos2_launch_ft").exists()
    assert (bundle / "chronos2_base").exists() and (bundle / "launch_prior.pkl").exists()

    decision = step_evaluate(data_dir, bundle, tmp_path / "eval", n_history=(0, 4), existing_max_items=20,
                             existing_windows=1)
    assert "promote" in decision and (tmp_path / "eval" / "metrics_new_launch.csv").exists()

    fc = step_forecast(data_dir, bundle, tmp_path / "fc")
    assert {"existing", "new_launch"} == set(fc["module"]) or "existing" in set(fc["module"])
    assert (fc["mean"] >= 0).all()


def test_service_json_roundtrip(data_dir, tmp_path):
    bundle = step_finetune(data_dir, tmp_path / "b", "covariate_regression", horizon=8)
    svc = ForecastService.load(tmp_path)  # finds the bundle in a nested folder like AZUREML_MODEL_DIR
    sales = pd.read_csv(data_dir / "sales.csv")
    plan = pd.read_csv(data_dir / "future_plan.csv")
    products = pd.read_csv(data_dir / "products.csv")
    items = sales[ID].unique()[:2].tolist()
    payload = {
        "sales": sales[sales[ID].isin(items)].to_dict("records"),
        "products": products[products[ID].isin(items + ["NEW_X"])].to_dict("records")
        + [{**products.iloc[0].to_dict(), ID: "NEW_X", LAUNCH: plan[TS].min()}],
        "future_plan": plan[plan[ID].isin(items)].to_dict("records")
        + [{**plan.iloc[0].to_dict(), ID: "NEW_X", TS: t} for t in sorted(plan[TS].unique())[:8]],
    }
    out = svc.predict_json(json.loads(json.dumps(payload, default=str)))
    df = pd.DataFrame(out["forecast"])
    assert set(df[ID]) == set(items) | {"NEW_X"}
    assert (df.loc[df[ID] == "NEW_X", "module"] == "new_launch").all()
    assert bundle.exists()
