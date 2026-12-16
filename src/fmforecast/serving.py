"""Model bundle + inference service shared by local runs, Azure ML jobs and the online endpoint.

Bundle layout (one folder = one registered Azure ML model):

    model_bundle/
      config.json             which models / covariates / horizon / thresholds
      launch_prior.pkl        fitted AnalogPrior (attribute level model + analog shapes)
      chronos2_base/          zero-shot Chronos-2 weights  -> existing products
      chronos2_launch_ft/     fine-tuned Chronos-2 weights -> new launches (short history)

If the bundle was built with the CPU baseline (`fm = covariate_regression`) the two
weight folders are absent and everything runs without torch.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .data.schema import ID, LAUNCH, TS, validate_products, validate_sales
from .models import get_model
from .newlaunch.forecaster import NewLaunchConfig, NewProductForecaster
from .router import forecast_portfolio

CONFIG = "config.json"
PRIOR = "launch_prior.pkl"


def find_bundle_root(path: str | Path) -> Path:
    """Azure ML mounts models under AZUREML_MODEL_DIR/<name>/...; locate the folder holding config.json."""
    path = Path(path)
    if (path / CONFIG).exists():
        return path
    hits = sorted(path.rglob(CONFIG), key=lambda p: len(p.parts))
    if not hits:
        raise FileNotFoundError(f"no {CONFIG} found under {path}")
    return hits[0].parent


def write_bundle(out_dir: str | Path, config: dict, prior) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / CONFIG).write_text(json.dumps(config, indent=2, default=str))
    with open(out / PRIOR, "wb") as f:
        pickle.dump(prior, f)
    return out


def _load_fm(kind: str, root: Path, subdir: str | None, device: str | None):
    if kind == "covariate_regression" or kind == "seasonal_naive":
        return get_model(kind)
    model_id = str(root / subdir) if subdir and (root / subdir).exists() else None
    kw = {"model_id": model_id} if model_id else {}
    if device:
        kw["device"] = device
    return get_model(kind, **kw)


class ForecastService:
    def __init__(self, config: dict, prior, fm_existing, fm_launch):
        self.config = config
        self.prior = prior
        self.fm_existing = fm_existing
        self.fm_launch = fm_launch
        self.launch_cfg = NewLaunchConfig(**config["launch_cfg"])

    @classmethod
    def load(cls, path: str | Path, device: str | None = "cpu") -> "ForecastService":
        root = find_bundle_root(path)
        cfg = json.loads((root / CONFIG).read_text())
        with open(root / PRIOR, "rb") as f:
            prior = pickle.load(f)
        fm_e = _load_fm(cfg["fm_existing"], root, cfg.get("existing_model_dir"), device)
        fm_l = _load_fm(cfg["fm_launch"], root, cfg.get("launch_model_dir"), device)
        return cls(cfg, prior, fm_e, fm_l)

    def predict(self, sales: pd.DataFrame, products: pd.DataFrame, future_plan: pd.DataFrame) -> pd.DataFrame:
        c = self.config
        sales = validate_sales(sales)
        products = validate_products(products)
        plan = future_plan.copy()
        plan[TS] = pd.to_datetime(plan[TS])
        plan[ID] = plan[ID].astype(str)
        covs = [v for v in c["covariates"] if v in sales.columns and v in plan.columns]
        step = pd.Timedelta(days=c.get("step_days", 7))
        nf = NewProductForecaster.from_prior(self.prior, self.fm_launch, self.launch_cfg, step, covs)
        return forecast_portfolio(
            sales, products, plan, self.fm_existing, c["horizon"], covs, c["min_history"],
            self.launch_cfg, quantiles=c["quantiles"], launch_forecaster=nf,
        )

    def predict_json(self, payload: dict) -> dict:
        """payload = {"sales": [...], "products": [...], "future_plan": [...]} (lists of row dicts)."""
        sales = pd.DataFrame(payload["sales"])
        products = pd.DataFrame(payload["products"])
        plan = pd.DataFrame(payload["future_plan"])
        if sales.empty:  # only brand-new products in the request
            sales = pd.DataFrame(columns=[ID, TS, "target"] + [c for c in plan.columns if c not in (ID, TS)])
        fc = self.predict(sales, products, plan)
        fc[TS] = fc[TS].dt.strftime("%Y-%m-%d")
        return {"forecast": fc.round(3).to_dict(orient="records")}


def make_config(fm_existing: str, fm_launch: str, horizon: int, quantiles, covariates, min_history: int,
                launch_cfg: NewLaunchConfig, existing_model_dir: str | None = None,
                launch_model_dir: str | None = None, extra: dict | None = None) -> dict:
    cfg = dict(
        fm_existing=fm_existing, fm_launch=fm_launch, horizon=horizon, quantiles=list(quantiles),
        covariates=list(covariates), min_history=min_history, step_days=7,
        existing_model_dir=existing_model_dir, launch_model_dir=launch_model_dir,
        launch_cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(launch_cfg).items()},
    )
    cfg.update(extra or {})
    return cfg


__all__ = ["ForecastService", "write_bundle", "make_config", "find_bundle_root", LAUNCH]
