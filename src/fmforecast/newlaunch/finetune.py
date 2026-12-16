"""Fine-tuning Chronos-2 for NEW-PRODUCT forecasting.

Why fine-tune?
--------------
Zero-shot Chronos-2 was pre-trained on generic time series. A product launch is a very
specific situation: the context is tiny (1-8 weeks), demand is ramping up, launch
promotions distort the first weeks, and we hand the model an extra covariate
(`analog_prior` = what similar past launches did). Fine-tuning teaches the model:

  * how to read 1-8 point contexts that start from zero,
  * how much to trust `analog_prior` vs the few observed weeks,
  * your business's promo / price response during launch.

Training data = "launch episodes"
---------------------------------
For every past launch in the training pool we take its first `max_age` weeks
(target + price/promo/holiday + analog_prior).  Chronos-2's trainer samples random
forecast origins inside each episode; with `min_past=1` origins start one week after
launch, so the model sees exactly the short-history situations it must handle.

`analog_prior` for a training product MUST be computed *out-of-fold* (the product is
excluded from its own analog pool), otherwise the model learns to copy a leaked answer.

Chronos-2 API used:  pipeline.fit(inputs, prediction_length, validation_inputs,
finetune_mode, learning_rate, num_steps, batch_size, context_length, min_past, output_dir)
which returns a NEW fine-tuned pipeline (the base model is untouched).
"""
from __future__ import annotations

import inspect
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..data.schema import ID, LAUNCH, TARGET, TS, age_in_periods
from .curves import launch_curves
from .forecaster import NewLaunchConfig
from .prior import AnalogPrior


@dataclass
class FinetuneConfig:
    base_model: str = "autogluon/chronos-2-small"   # 28M params, CPU friendly. "amazon/chronos-2" = 120M
    prediction_length: int = 13
    max_age: int = 40               # weeks of each launch episode used for training
    context_length: int = 64
    min_past: int = 1               # train on contexts as short as 1 week
    finetune_mode: str = "full"     # "full" or "lora" (lora needs `pip install peft`)
    learning_rate: float = 1e-5
    num_steps: int = 300
    batch_size: int = 32
    n_folds: int = 5                # out-of-fold analog prior
    val_fraction: float = 0.15
    covariates: Sequence[str] = field(default_factory=lambda: ["price", "promo", "holiday"])
    use_analog_prior: bool = True
    device: str | None = None
    seed: int = 0


# ----------------------------------------------------------------------------- data
def launch_episodes(sales: pd.DataFrame, products: pd.DataFrame, cutoff: pd.Timestamp, max_age: int,
                    step: pd.Timedelta, exclude: set[str] | None = None) -> dict[str, pd.DataFrame]:
    """First `max_age` weeks of every launch that is fully observed before `cutoff`."""
    data_start = sales[TS].min()
    p = products[(products[LAUNCH] >= data_start) & (products[LAUNCH] + step * (max_age - 1) <= cutoff)]
    if exclude:
        p = p[~p[ID].isin(exclude)]
    s = sales[sales[ID].isin(p[ID]) & (sales[TS] <= cutoff)].merge(p[[ID, LAUNCH]], on=ID)
    s["age"] = age_in_periods(s[TS], s[LAUNCH], step)
    s = s[(s["age"] >= 0) & (s["age"] < max_age)].sort_values([ID, "age"])
    eps = {k: g.reset_index(drop=True) for k, g in s.groupby(ID) if len(g) == max_age}
    return eps


def out_of_fold_prior(sales, products, cutoff, step, items: list[str], launch_cfg: NewLaunchConfig,
                      max_age: int, n_folds: int = 5, seed: int = 0) -> dict[str, np.ndarray]:
    """analog_prior(age) for each training product, using analogs from OTHER folds only."""
    curves = launch_curves(sales, products, cutoff, max_age, step, "volume", launch_cfg.category_col)
    curves = curves.loc[[i for i in items if i in curves.index]]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(curves))
    folds = np.array_split(order, n_folds)
    prior_by_item: dict[str, np.ndarray] = {}
    c = launch_cfg
    for f in folds:
        test_ids = curves.index[f]
        train = curves.drop(index=test_ids)
        prior = AnalogPrior(c.cat_cols, c.num_cols, c.k, c.level_window, c.match_on, c.n_samples, seed).fit(products, train)
        paths = prior.sample(products[products[ID].isin(test_ids)])
        for item, sims in paths.items():
            prior_by_item[item] = sims.mean(axis=0)
    return prior_by_item


def build_training_inputs(episodes: dict[str, pd.DataFrame], prior: dict[str, np.ndarray] | None,
                          covariates: Sequence[str], future_as_none: bool = True,
                          prediction_length: int | None = None) -> list[dict]:
    """Convert episodes to the dict format accepted by Chronos2Pipeline.fit()."""
    inputs = []
    for item, ep in episodes.items():
        past = {c: ep[c].to_numpy(np.float32) for c in covariates}
        if prior is not None:
            if item not in prior:
                continue
            past["analog_prior"] = prior[item][: len(ep)].astype(np.float32)
        if future_as_none:
            fut = {k: None for k in past}      # keys mark covariates as known-future
        else:
            fut = {k: np.zeros(prediction_length, np.float32) for k in past}
        inputs.append({"target": ep[TARGET].to_numpy(np.float32), "past_covariates": past, "future_covariates": fut})
    return inputs


def prepare_finetune_data(sales, products, cutoff, step, cfg: FinetuneConfig, launch_cfg: NewLaunchConfig,
                          exclude: set[str] | None = None):
    """Returns (train_episodes, val_episodes, oof_prior)."""
    eps = launch_episodes(sales, products, cutoff, cfg.max_age, step, exclude)
    if len(eps) < 20:
        raise ValueError(f"only {len(eps)} complete launch episodes before {cutoff.date()} - need >= 20")
    prior = None
    if cfg.use_analog_prior:
        prior = out_of_fold_prior(sales, products, cutoff, step, list(eps), launch_cfg, cfg.max_age,
                                  cfg.n_folds, cfg.seed)
    ids = sorted(eps)
    rng = np.random.default_rng(cfg.seed)
    val_ids = set(rng.choice(ids, max(2, int(len(ids) * cfg.val_fraction)), replace=False))
    train = {k: v for k, v in eps.items() if k not in val_ids}
    val = {k: v for k, v in eps.items() if k in val_ids}
    return train, val, prior


# --------------------------------------------------------------------------- training
def finetune_chronos2(train_inputs: list[dict], val_inputs: list[dict] | None, cfg: FinetuneConfig,
                      output_dir: str | Path, rebuild_inputs=None) -> Path:
    """Fine-tune Chronos-2 and save it with save_pretrained(). Returns the model directory.

    rebuild_inputs: optional callable(future_as_none: bool) -> (train, val), used to retry with
    explicit future-covariate arrays if this chronos version rejects `None` placeholders.
    """
    import torch
    from chronos import BaseChronosPipeline

    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    pipe = BaseChronosPipeline.from_pretrained(cfg.base_model, device_map=device)
    wanted = dict(
        inputs=train_inputs, prediction_length=cfg.prediction_length, validation_inputs=val_inputs or None,
        finetune_mode=cfg.finetune_mode, learning_rate=cfg.learning_rate, num_steps=cfg.num_steps,
        batch_size=cfg.batch_size, context_length=cfg.context_length, min_past=cfg.min_past,
        output_dir=str(output_dir / "trainer"),
    )
    allowed = inspect.signature(pipe.fit).parameters
    kwargs = {k: v for k, v in wanted.items() if k in allowed}
    try:
        ft = pipe.fit(**kwargs)
    except (TypeError, ValueError, AttributeError) as err:
        if rebuild_inputs is None:
            raise
        print(f"[finetune] retrying with explicit future covariate arrays ({err})")
        kwargs["inputs"], val = rebuild_inputs(False)
        if "validation_inputs" in kwargs:
            kwargs["validation_inputs"] = val or None
        ft = pipe.fit(**kwargs)

    model = getattr(ft, "model", None)
    if model is not None and hasattr(model, "merge_and_unload"):  # LoRA -> plain weights for serving
        try:
            ft.model = model.merge_and_unload()
        except Exception as e:  # pragma: no cover
            print(f"[finetune] could not merge LoRA weights: {e}")
    save_dir = output_dir / "chronos2_launch_ft"
    ft.save_pretrained(str(save_dir))
    (save_dir / "finetune_config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    return save_dir


def save_base_model(base_model: str, output_dir: str | Path) -> Path:
    """Copy the zero-shot base weights into the bundle so serving needs no internet."""
    from chronos import BaseChronosPipeline

    d = Path(output_dir) / "chronos2_base"
    BaseChronosPipeline.from_pretrained(base_model, device_map="cpu").save_pretrained(str(d))
    return d
