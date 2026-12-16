"""The three steps of the end-to-end pipeline. The same functions run
locally (scripts/run_pipeline_local.py) and as Azure ML pipeline steps (azureml/components/*.py).

  1. step_finetune : fine-tune Chronos-2 on launch episodes, fit the launch prior, write the model bundle
  2. step_evaluate : leak-free backtests  zero-shot vs fine-tuned (new launches) + existing products;
                     writes metrics and a promotion decision (register the model or not)
  3. step_forecast : load the bundle exactly like the online endpoint does and forecast the plan horizon
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .data.schema import ID, LAUNCH, TS, covariate_columns, infer_freq, validate_products, validate_sales
from .evaluation.metrics import score_table
from .existing import ExistingConfig, run_backtest, summarize
from .newlaunch import NewLaunchConfig, run_launch_backtest
from .newlaunch.curves import launch_curves
from .newlaunch.finetune import (FinetuneConfig, build_training_inputs, finetune_chronos2,
                                 prepare_finetune_data, save_base_model)
from .newlaunch.prior import AnalogPrior
from .serving import ForecastService, make_config, write_bundle

BASELINES = ("covariate_regression", "seasonal_naive")


def _log_metrics(metrics: dict):
    """Log to MLflow when a tracking server is configured (Azure ML jobs set MLFLOW_TRACKING_URI)."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and pd.notna(v):
                mlflow.log_metric(k, float(v))
    except Exception as e:  # pragma: no cover
        print(f"[mlflow] logging skipped: {e}")


def load_data(data_dir: str | Path):
    d = Path(data_dir)
    sales = validate_sales(pd.read_csv(d / "sales.csv"))
    products = validate_products(pd.read_csv(d / "products.csv"))
    return sales, products


def holdout_launches(products: pd.DataFrame, sales: pd.DataFrame, holdout_weeks: int = 60, horizon: int = 13):
    """Test launches for evaluation: the `is_test_launch` flag if present, else recent launches."""
    if "is_test_launch" in products.columns and products["is_test_launch"].sum() > 0:
        return products.loc[products["is_test_launch"] == 1, ID].tolist()
    end = sales[TS].max()
    m = (products[LAUNCH] >= end - pd.Timedelta(weeks=holdout_weeks)) & (
        products[LAUNCH] <= end - pd.Timedelta(weeks=horizon + 8))
    return products.loc[m, ID].tolist()


# ------------------------------------------------------------------------------- step 1
def step_finetune(data_dir, out_dir, model: str = "chronos2", ft_cfg: FinetuneConfig | None = None,
                  horizon: int = 13, min_history: int = 26) -> Path:
    sales, products = load_data(data_dir)
    step = infer_freq(sales)
    ft_cfg = ft_cfg or FinetuneConfig(prediction_length=horizon)
    covs = [c for c in ft_cfg.covariates if c in sales.columns]
    ft_cfg = replace(ft_cfg, covariates=covs, prediction_length=horizon)
    launch_max_age = min_history + horizon + 1
    launch_cfg = NewLaunchConfig(horizon=horizon, max_age=launch_max_age)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_items = holdout_launches(products, sales, horizon=horizon)
    pool_cutoff = products.loc[products[ID].isin(test_items), LAUNCH].min() - step
    report = {"pool_cutoff": str(pool_cutoff.date()), "n_test_launches": len(test_items)}

    existing_dir = launch_dir = None
    if model in BASELINES:
        fm_existing = fm_launch = model
        report["finetuned"] = False
    else:
        # fine-tune ONLY on launches completed before the first test launch -> fair evaluation
        train, val, prior = prepare_finetune_data(sales, products, pool_cutoff, step, ft_cfg, launch_cfg,
                                                  exclude=set(test_items))
        report.update(n_train_episodes=len(train), n_val_episodes=len(val))
        print(f"[finetune] {len(train)} train / {len(val)} val launch episodes, cutoff {pool_cutoff.date()}")

        def rebuild(future_as_none: bool):
            return (build_training_inputs(train, prior, covs, future_as_none, horizon),
                    build_training_inputs(val, prior, covs, future_as_none, horizon))

        tr_in, va_in = rebuild(True)
        launch_path = finetune_chronos2(tr_in, va_in, ft_cfg, out, rebuild_inputs=rebuild)
        base_path = save_base_model(ft_cfg.base_model, out)
        existing_dir, launch_dir = base_path.name, launch_path.name
        fm_existing = fm_launch = "chronos2"
        report["finetuned"] = True

    # launch prior for SERVING: all launches observed up to the end of the data
    curves = launch_curves(sales, products, sales[TS].max(), launch_max_age, step, "volume", launch_cfg.category_col)
    prior = AnalogPrior(launch_cfg.cat_cols, launch_cfg.num_cols, launch_cfg.k, launch_cfg.level_window,
                        launch_cfg.match_on, launch_cfg.n_samples, launch_cfg.seed).fit(products, curves)
    report["n_prior_launch_curves"] = len(curves)

    cfg = make_config(fm_existing, fm_launch, horizon, launch_cfg.quantiles, covariate_columns(sales),
                      min_history, launch_cfg, existing_dir, launch_dir,
                      extra={"base_model": ft_cfg.base_model if model not in BASELINES else model,
                             "finetune": report})
    write_bundle(out, cfg, prior)
    (out / "finetune_report.json").write_text(json.dumps(report, indent=2))
    _log_metrics({k: v for k, v in report.items() if isinstance(v, (int, float))})
    print(f"[finetune] bundle written to {out.resolve()}")
    return out


# ------------------------------------------------------------------------------- step 2
def step_evaluate(data_dir, model_dir, out_dir, n_history=(0, 1, 4, 8), existing_max_items: int = 80,
                  existing_windows: int = 2, tolerance: float = 0.0) -> dict:
    sales, products = load_data(data_dir)
    svc = ForecastService.load(model_dir)
    cfg = svc.config
    horizon = cfg["horizon"]
    covs = [c for c in cfg["covariates"] if c in sales.columns]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lcfg = replace(svc.launch_cfg, max_age=max(n_history) + horizon + 1)
    test_items = holdout_launches(products, sales, horizon=horizon)
    tables = []
    for label, fm in (("zero-shot", svc.fm_existing), ("fine-tuned", svc.fm_launch)):
        _, t = run_launch_backtest(sales, products, fm, lcfg, test_items, n_history, ["analog"], covs)
        t["model"] = label
        tables.append(t)
    nl = pd.concat(tables, ignore_index=True)
    nl = nl[~(nl["method"].str.startswith("benchmark") & (nl["model"] == "fine-tuned"))]
    nl.to_csv(out / "metrics_new_launch.csv", index=False)

    fm_rows = nl[(nl["n_history"] > 0) & ~nl["method"].str.startswith("benchmark")]
    wql = fm_rows.groupby("model")["WQL"].mean()
    promote = bool(wql.get("fine-tuned", float("inf")) <= wql.get("zero-shot", float("inf")) * (1 + tolerance))
    if not cfg["finetune"].get("finetuned", False):
        promote = True  # baseline bundle: nothing to compare, allow registration for demos

    ecfg = ExistingConfig(horizon=horizon, n_windows=existing_windows, step=horizon)
    efc = run_backtest(sales, {"univariate": (svc.fm_existing, []), "covariates": (svc.fm_existing, covs)},
                       ecfg, max_items=existing_max_items)
    ex = summarize(efc)
    ex.to_csv(out / "metrics_existing.csv", index=False)

    decision = {
        "promote": promote,
        "new_launch_mean_WQL_n>=1": {k: round(float(v), 4) for k, v in wql.items()},
        "existing_WAPE": {r["model"]: round(float(r["WAPE"]), 4) for _, r in ex.iterrows()},
    }
    (out / "decision.json").write_text(json.dumps(decision, indent=2))
    metrics = {f"nl_WQL_{m.replace('-', '_')}": v for m, v in wql.items()}
    for _, r in nl.iterrows():
        if not r["method"].startswith("benchmark"):
            metrics[f"nl_WAPE_n{int(r['n_history'])}_{r['model'].replace('-', '_')}"] = r["WAPE"]
    metrics.update({f"existing_WAPE_{r['model']}": r["WAPE"] for _, r in ex.iterrows()})
    metrics["promote"] = int(promote)
    _log_metrics(metrics)
    print(nl.round(3).to_string(index=False))
    print(ex.round(3).to_string(index=False))
    print(json.dumps(decision, indent=2))
    return decision


# ------------------------------------------------------------------------------- step 3
def step_forecast(data_dir, model_dir, out_dir) -> pd.DataFrame:
    d = Path(data_dir)
    sales, products = load_data(d)
    plan = pd.read_csv(d / "future_plan.csv")
    svc = ForecastService.load(model_dir)
    fc = svc.predict(sales, products, plan)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out / "forecast.csv", index=False)
    print(fc.groupby("module")[ID].nunique().rename("items"))
    if (d / "future_actuals.csv").exists():
        act = pd.read_csv(d / "future_actuals.csv", parse_dates=[TS])
        act[ID] = act[ID].astype(str)
        sc = score_table(fc.merge(act, on=[ID, TS]), ["module"])
        sc.to_csv(out / "forecast_accuracy.csv", index=False)
        _log_metrics({f"forecast_WAPE_{r['module']}": r["WAPE"] for _, r in sc.iterrows()})
        print(sc.round(3).to_string(index=False))
    return fc
