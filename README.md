# fm-demand-forecasting

Demand forecasting with **time-series foundation models (TSFMs)**. It has two modules:

| Module | Problem | Core idea |
|---|---|---|
| `fmforecast.existing` | Products with sales history | Zero-shot **Chronos-2** / **TimesFM**, run **with and without covariates**, checked with a rolling-origin backtest against baselines |
| `fmforecast.newlaunch` | **New products** with **no** or **little** history (cold start) | Attribute + analog **launch prior**. From the first week of sales, the FM uses the prior as a known-future covariate and calibrates it on the observed weeks |

A router (`fmforecast.router.forecast_portfolio`) sends each product to the right module based on how much history it has.

```
                      ┌──────────────────────── products.csv (attributes, launch_date)
 sales.csv ──┐        │
 future_plan ┼──► router ──► n_history >= 26 ──► existing:  FM(history, covariates) ───────────────┐
 (price,     │        │                                                                            ├─► forecast.csv
  promo,     │        └────► n_history <  26 ──► new launch: n=0  → level(attrs) × shape(analogs)  │   mean + q10/q50/q90
  holiday)   │                                               n≥1  → FM(short history, covariates   │
             │                                                        + analog_prior covariate)  ──┘
```

---

## 1. Repository layout

```
fm-demand-forecasting/
├── pyproject.toml
├── src/fmforecast/
│   ├── data/
│   │   ├── schema.py        # canonical long format + leak-free window splitting
│   │   ├── synthetic.py     # synthetic retail generator (attributes, launches, price/promo/holiday)
│   │   └── m5.py            # M5 (Walmart) → weekly canonical format
│   ├── models/
│   │   ├── base.py          # ForecastModel interface (same output for every model)
│   │   ├── chronos2.py      # Amazon Chronos-2 (primary; Apache-2.0)
│   │   ├── timesfm_model.py # Google TimesFM 2.5 (+XReg) and TimesFM 3.0 (non-commercial weights)
│   │   └── baselines.py     # seasonal naive, covariate ridge regression
│   ├── existing/pipeline.py # Module 1: rolling-origin backtest, production forecast
│   ├── newlaunch/
│   │   ├── curves.py        # launch curves indexed by age (weeks since launch)
│   │   ├── prior.py         # attribute level model (GBM quantiles) + kNN analog shapes + Monte-Carlo
│   │   ├── forecaster.py    # Module 2: NewProductForecaster (analog / category_share, FM calibration)
│   │   ├── finetune.py      # fine-tune Chronos-2 on launch episodes (out-of-fold analog prior)
│   │   └── evaluate.py      # leak-free launch backtest at 0/1/4/8 weeks of history
│   ├── evaluation/metrics.py# WAPE, Bias, MASE, WQL, 80% coverage
│   ├── router.py            # portfolio forecast: routes items to the right module
│   ├── serving.py           # model bundle + ForecastService (used by jobs AND the endpoint)
│   ├── pipeline_steps.py    # step_finetune / step_evaluate / step_forecast
│   └── viz.py
├── scripts/
│   ├── make_synthetic.py    # build demo dataset (+ future plan + upcoming launches)
│   ├── prepare_m5.py        # convert raw M5 CSVs
│   ├── run_existing.py      # Module 1 experiment
│   ├── run_new_launch.py    # Module 2 experiment
│   ├── forecast.py          # production-style portfolio forecast
│   └── run_pipeline_local.py# fine-tune -> evaluate -> forecast, locally
├── azureml/                 # Azure ML: environment, pipeline components, deployment, schedule
│   ├── environment/conda.yaml
│   ├── components/          # finetune.py, evaluate.py, forecast.py (thin wrappers)
│   ├── common.py            # workspace connection, compute, environment, pipeline definition
│   ├── run_pipeline.py      # submit pipeline + register model if it passes evaluation
│   ├── deploy_online.py     # managed online endpoint + test call
│   ├── deploy/score.py      # endpoint scoring script
│   ├── schedule_pipeline.py # monthly retraining
│   └── cleanup.py
├── docs/AZURE_DEPLOYMENT.md # step-by-step guide from a free Azure account
├── tests/                   # fast tests (no GPU, no downloads; Chronos is faked)
└── .github/workflows/ci.yml
```

---

## 2. Step-by-step setup

### Step 1: Create the GitHub repository
1. On GitHub, click **New repository**. Name it `fm-demand-forecasting`, leave it empty (no README), and click **Create**.
2. Locally, unzip this project and push it:
```bash
cd fm-demand-forecasting
git init -b main
git add .
git commit -m "Initial commit: FM demand forecasting (existing + new launch modules)"
git remote add origin https://github.com/<your-user>/fm-demand-forecasting.git
git push -u origin main
```
3. Optional: add a licence (**Add file → Create new file → `LICENSE` → Choose a licence template → Apache-2.0**).

### Step 2: Create the environment
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                 # core: numpy, pandas, sklearn, scipy, matplotlib
pip install -e ".[chronos]"                             # Chronos-2  (pulls torch; CPU works, GPU is faster)
pip install -e ".[timesfm]"                             # optional: TimesFM
pytest -q                                               # 9 tests, ~15 s, no downloads
```
> On a machine with an NVIDIA GPU, install the matching CUDA build of torch first (https://pytorch.org). Google Colab works out of the box.

### Step 3: Get data
**Option A: synthetic (default, recommended to start)**
```bash
python scripts/make_synthetic.py --out data/synthetic
```
This produces 300 products over 4 years of weekly sales. It includes 60 "test launches" in the last year for the cold-start backtest, plus 12 products that launch *inside* the future plan window with zero history. Covariates are `price` (with promo discounts), `promo` (flag) and `holiday` (flag). Attributes are `category`, `brand`, `brand_tier`, `pack_size`, `list_price` and `is_line_extension`.

Why synthetic? Public datasets rarely combine **rich product attributes, many launches and known-future covariates**. Here the true mechanics are known, so you can check whether a model really uses the covariates. Demand is generated as
`level(attributes) × lifecycle(age) × seasonality × price^elasticity × promo lift × holiday lift × trend`,
with negative-binomial noise. See `src/fmforecast/data/synthetic.py`.

**Option B: M5 / Walmart (real data, open)**
```bash
pip install kaggle      # needs a free Kaggle account + API token in ~/.kaggle/kaggle.json
kaggle competitions download -c m5-forecasting-accuracy -p data/m5_raw   # accept the rules on the website first
unzip data/m5_raw/m5-forecasting-accuracy.zip -d data/m5_raw
python scripts/prepare_m5.py --raw data/m5_raw --store CA_1 --depts FOODS_3 HOUSEHOLD_1 --out data/m5_weekly
```
M5 provides real price, SNAP days and calendar events. Many items start selling partway through the data, which gives real launch examples. Its attributes are thin (dept, category, price band), so cold-start accuracy will be lower than on the synthetic set.

Other open datasets you can map to the same schema: **Corporación Favorita** (Kaggle; has an `onpromotion` covariate and new items) and **Rossmann** (store level, promos, holidays).

**Option C: your own data.** Produce two CSVs:
```
sales.csv     item_id, timestamp, target, <covariates...>        (one row per item per week, from launch onward)
products.csv  item_id, launch_date, <categorical/numeric attributes...>
future_plan.csv  item_id, timestamp, <same covariates>            (planned price/promo/holidays for the horizon)
```

### Step 4: Module 1, existing products
```bash
# baselines only (no torch needed)
python scripts/run_existing.py --data data/synthetic --models seasonal_naive covariate_regression
# foundation models, each run univariate AND with covariates
python scripts/run_existing.py --data data/synthetic --models seasonal_naive covariate_regression chronos2 timesfm2.5
# M5
python scripts/run_existing.py --data data/m5_weekly --covariates price holiday snap_days --models chronos2 --max-items 300
```
Outputs go to `results/existing/`: `metrics.csv`, `backtest_forecasts.csv` and `example_forecasts.png`.

### Step 5: Module 2, new launches
```bash
python scripts/run_new_launch.py --data data/synthetic --fm chronos2_xlearn          # Chronos-2 with cross-learning
python scripts/run_new_launch.py --data data/synthetic --fm covariate_regression     # CPU-only fallback
python scripts/run_new_launch.py --data data/m5_weekly --fm chronos2 \
    --cat-cols dept_id cat_id price_band --num-cols list_price --category-col dept_id \
    --covariates price holiday snap_days
```
Outputs go to `results/new_launch/`: accuracy by **weeks of history available (0, 1, 4, 8)**, compared against two naive benchmarks.

### Step 6: Production-style forecast for the whole portfolio
```bash
python scripts/forecast.py --data data/synthetic --fm chronos2 --horizon 13
```
This writes `results/forecast/forecast.csv` with `item_id, timestamp, mean, q0.1, q0.5, q0.9, module, n_history`. On the synthetic data the script also scores itself against `future_actuals.csv`.

---

## 3. Methodology

### Module 1: existing products
* **Zero-shot FM.** No training is needed. The context is the item's history, and the output is quantiles (P10/P50/P90) plus a mean.
* **Without covariates**, the FM sees the target history only.
* **With covariates**, known-future values are added: planned price, promo calendar and holidays.
  * **Chronos-2** handles these natively. A column that appears in both `context` and `future` is treated as *known-future*. A column only in `context` is *past-only* (pass `past_only_covariates=[...]` to the wrapper). Categorical covariates are supported.
  * **TimesFM 2.5** uses *XReg*: an in-context ridge regression on the covariates combined with the TimesFM forecast. **TimesFM 3.0** supports covariates natively, but its weights are **non-commercial**.
* **Evaluation** is a rolling-origin backtest (4 windows × 13 weeks), so the model never sees data after the cutoff. Metrics are WAPE, Bias, MASE, WQL (probabilistic) and Cov80 (calibration, target 0.80).
* **Rule:** always compare against `seasonal_naive` and `covariate_regression`. If the FM doesn't beat them, check the data before blaming the model.

> **Covariate caveat.** In a backtest the "future" covariates are the *realised* values. In production you must supply the *planned* values. If your promo plan is unreliable, the covariate model will look better in the backtest than it performs live.

### Module 2: new products (cold start)

**A. Zero history (n = 0), before launch**
1. **Launch curves.** Every past launch is re-indexed by *age* (weeks since launch) and split into a **level** (mean of the first 8 weeks) and a **shape** (curve ÷ level).
2. **Level model.** Gradient-boosted *quantile* regression of `log(level)` on the attributes (category, brand, tier, pack, price, line-extension flag, launch season). This answers "how big?".
3. **Shape.** The k = 10 nearest **analog** products in the same category, found by attribute similarity and weighted by distance. This answers "what trajectory?".
4. **Uncertainty.** Monte-Carlo sampling of level and analog shape gives P10/P50/P90.
5. Optional `method="category_share"`: the FM forecasts the **category total**, which has long history, seasonality, holidays and covariates. That forecast is multiplied by the predicted **share** curve of the new item. This is how the FM contributes even when the product has no sales.

**B. Little history (1 ≤ n < 26 weeks), just after launch**
* The FM receives the product's few observed weeks, its planned price/promo covariates, and a covariate called **`analog_prior`**: the prior from step A, known for past *and* future weeks. Chronos-2 learns in context how the launch compares with its analogs (for example, 30% above) and carries that over to the horizon. With `chronos2_xlearn`, all new launches in a batch also inform each other through group attention.
* Shrinkage: `final = w·FM + (1−w)·prior` with `w = n/(n+4)`. With one week of data the prior still dominates; by 8–12 weeks the FM dominates. Set `blend_k=0` to turn this off.
* After about 26 weeks the router moves the item to Module 1.

**Evaluation.** For each test launch, forecasts are made from 0, 1, 4 and 8 weeks after launch. The analog pool is fitted only on launches completed before the first test launch, so there is no leakage. Benchmarks are the *category-average launch curve* and the *mean of observed weeks*.

---

### Fine-tuning Chronos-2 for new launches (`newlaunch/finetune.py`)
Zero-shot Chronos-2 never saw your launch dynamics. Fine-tuning adapts it to the exact task it performs in Module 2: forecasting from **1–8 weeks** of post-launch sales plus an `analog_prior` covariate.

1. **Launch episodes.** The training data is the first 40 weeks of every past launch that finished before the evaluation cutoff. Each episode carries the target plus `price`, `promo`, `holiday` and `analog_prior`.
2. **Out-of-fold prior.** A product's `analog_prior` is computed with that product left out of the analog pool (5-fold). Otherwise the model would learn to copy a leaked answer.
3. **Training.** The episodes go to `Chronos2Pipeline.fit(...)` with `min_past=1`. The trainer then samples forecast origins from 1 week after launch onward. Covariates are marked as known-future. Defaults: `autogluon/chronos-2-small` (28M, CPU-friendly), full fine-tuning, `lr=1e-5`, 300 steps, batch 32. `--finetune-mode lora` is also available.
4. **Gated promotion.** `step_evaluate` backtests **zero-shot vs fine-tuned** on held-out launches at 0/1/4/8 weeks of history. The fine-tuned model is registered only if its mean WQL at n ≥ 1 is not worse than zero-shot's.
5. **Serving.** The bundle keeps **both** models. Zero-shot Chronos-2 serves existing products, where fine-tuning on launch episodes could hurt. The fine-tuned model serves short-history launches.

```bash
python scripts/make_synthetic.py --out data/synthetic_ft --n-existing 600       # ~220 past launches
pip install -e ".[chronos]"
python scripts/run_pipeline_local.py --data data/synthetic_ft --model chronos2 --num-steps 300
#   results/pipeline/model_bundle/   evaluation/metrics_new_launch.csv   evaluation/decision.json   forecast/forecast.csv
```

### Deploying on Azure Machine Learning
See **[docs/AZURE_DEPLOYMENT.md](docs/AZURE_DEPLOYMENT.md)**. It covers everything from creating a free Azure account through the pipeline, model registration, a real-time endpoint, monthly retraining and cleanup. All of it runs on CPU, so it fits the free trial.

## 4. Reference results (synthetic data, CPU baselines)

These numbers were produced with the built-in **baselines** only. Run the commands above with `chronos2` / `timesfm2.5` to add the foundation-model rows on your machine.

**Existing products** (4 windows × 13 weeks, 120 items per window):

| model | WAPE | Bias | WQL | Cov80 | MASE |
|---|---|---|---|---|---|
| covariate_regression + covariates | **0.269** | +0.088 | **0.164** | 0.75 | **0.63** |
| covariate_regression (no covariates) | 0.320 | +0.091 | 0.194 | 0.76 | 0.73 |
| seasonal_naive | 0.401 | +0.091 | 0.269 | 0.85 | 0.91 |

**New launches** (60 launches, 13-week horizon; WAPE by weeks of history):

| method | n=0 | n=1 | n=4 | n=8 |
|---|---|---|---|---|
| benchmark: category-average curve | 0.697 | 0.683 | 0.649 | 0.638 |
| benchmark: mean of observed weeks | n/a | 0.600 | 0.395 | 0.389 |
| analog prior (+ model calibration when n ≥ 1) | **0.413** | 0.371 | **0.307** | 0.320 |
| category_share prior (+ calibration) | **0.410** | **0.369** | 0.309 | **0.307** |

| Existing products (baselines) | New launches, zero history |
|---|---|
| ![](docs/images/existing_baseline.png) | ![](docs/images/new_launch_n0_baseline.png) |

---

## 5. Models and licences

| Model | Install | Covariates | Weights licence |
|---|---|---|---|
| Chronos-2 (`amazon/chronos-2`, 120M) | `pip install "chronos-forecasting>=2.0"` | native: past-only + known-future, numeric + categorical, cross-learning | Apache-2.0 |
| TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`) | `pip install "timesfm[torch,xreg]"` | via XReg (ridge + FM) | check model card |
| TimesFM 3.0 (`google/timesfm-3.0-pytorch`) | `pip install "timesfm[torch]"` | native past-only / past+future | **non-commercial** |

Adding another FM (for example Moirai, TiRex, Toto or TabPFN-TS) takes three steps: subclass `ForecastModel`, implement `predict()` so it returns `item_id, timestamp, mean, q…`, and register it in `models/__init__.py`.

> The FM libraries change quickly. If a wrapper call fails after an upgrade, check the library README. Only the glue code in `models/chronos2.py` and `models/timesfm_model.py` should need changes.

---

## 6. Roadmap ideas
* Fine-tune Chronos-2 on your own history, then compare zero-shot vs fine-tuned.
* Hierarchical reconciliation (SKU → category → total).
* Text embeddings of product descriptions as attributes for analog search.
* Cannibalisation: model the effect of a launch on its siblings' demand.
* Experiment tracking (MLflow) and a scheduled batch job (GitHub Actions or Airflow).
