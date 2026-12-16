# Deploying the pipeline on Azure Machine Learning (step by step, from a free account)

This guide takes you from **no Azure account** to:

1. a **pipeline** in Azure ML studio: *fine-tune Chronos-2 for new launches → evaluate (zero-shot vs fine-tuned) → batch forecast*,
2. a **registered model** (the model bundle), registered only if fine-tuning beat zero-shot,
3. a **real-time REST endpoint** that forecasts existing products and new launches,
4. an optional **monthly retraining schedule**.

Everything is sized to fit the **free account (CPU only)**.

```
 your laptop / Cloud Shell                         Azure Machine Learning workspace
 ─────────────────────────                         ────────────────────────────────────────────────────
 data/synthetic_ft/*.csv ──upload──► Data asset "demand-synthetic"
 azureml/run_pipeline.py ──submit──► Pipeline (cpu-cluster, scales 0→1→0)
                                       1 finetune  ──► model_bundle/ (Chronos-2 base + fine-tuned + launch prior)
                                       2 evaluate  ──► metrics + decision.json  (MLflow metrics in Studio)
                                       3 forecast  ──► forecast.csv
                                    ◄── decision.json: promote? ──► Model "fm-demand-forecaster" (registered)
 azureml/deploy_online.py ─────────► Managed online endpoint  (score.py + model)  ◄── REST calls / Studio "Test"
 azureml/schedule_pipeline.py ─────► Schedule: 1st of each month 02:00 IST
```

---

## Part A: Create the free Azure account

1. Go to **https://azure.microsoft.com/free** and click **Try Azure for free** (or *Start free*).
2. Sign in with a **Microsoft account** (Outlook/Hotmail) or a **GitHub account**, or create a new one.
3. Fill in the profile: country (India), name, phone.
4. **Identity verification:** enter the code sent by SMS or call.
5. **Card verification:** use a credit or debit card. **Prepaid cards are not accepted.** A small temporary authorization is placed on the card and reversed afterwards. You are **not charged** unless you later choose to upgrade to pay-as-you-go.
   > If card verification fails with an Indian card, check in your bank app that online and international transactions are enabled, then retry.
6. Accept the agreement and click **Sign up**. You land in the **Azure portal**: https://portal.azure.com.

**What the free account gives you (check the current offer page; terms change):**
- **$200 credit** (shown in your local currency) to use **within 30 days**, plus some always-free services.
- After 30 days, or once the credit is used up, services are **disabled** unless you upgrade to **pay-as-you-go**. Upgrading before day 30 keeps the remaining credit.
- **Limits that matter for this project:**
  - **No GPU.** GPU VM families start at 0 quota.
  - A **small vCPU quota per region.**
  - Free subscriptions **cannot request quota increases.**

  That's why this guide uses **CPU** and the 28M-parameter **Chronos-2-small**.

**Recommended:** in the portal, search **Cost Management → Budgets → + Add** and create a budget (for example ₹2,000) with an email alert at 50% and 90%.

---

## Part B: Create the Azure ML workspace

### B1. Resource group
Portal → search **Resource groups** → **+ Create**.
- Subscription: *Azure subscription 1* (your free trial)
- Name: `rg-fmforecast`
- Region: one close to you, for example **Central India** (or East US if quota there is better; see B3)

Click **Review + create → Create**.

### B2. Azure Machine Learning workspace
Portal → search **Azure Machine Learning** → **+ Create → New workspace**.
- Resource group: `rg-fmforecast`
- Name: `ws-fmforecast`
- Region: **same as the resource group**
- Storage account, Key vault and Application insights: leave the auto-created defaults.
- Container registry: leave **None**. One is created automatically the first time an environment image is built.

Click **Review + create → Create** (about 2–3 minutes), then **Go to resource → Launch studio**. Studio lives at **https://ml.azure.com**.

> If you get *"The subscription is not registered to use namespace Microsoft.MachineLearningServices"*, go to the portal, then **Subscriptions → your subscription → Resource providers**. Register `Microsoft.MachineLearningServices`, then also `Microsoft.ContainerRegistry` and `Microsoft.ContainerInstance`, and retry.

### B3. Check your vCPU quota (important on the free trial)
Portal → search **Quotas** → **Compute** → filter by your subscription and region. Note:
- **Total Regional vCPUs**
- **Standard DSv2 Family vCPUs** (this guide uses `Standard_DS3_v2` (4 vCPU, 14 GB) for training and `Standard_DS2_v2` (2 vCPU, 7 GB) for the endpoint)

How the quota is used:

| Resource | VM | vCPUs counted |
|---|---|---|
| Training cluster (`cpu-cluster`, 0→1 node, auto scale-down after 2 min) | Standard_DS3_v2 | 4 while a job runs, **0 when idle** |
| Online endpoint, 1 instance | Standard_DS2_v2 | **4** (Azure ML reserves 20% extra: ceil(1.2 × 1) × 2 vCPU) |
| Compute instance (optional notebook VM) | any | its size, while running |

With a 4-vCPU regional limit, **training and the endpoint cannot run at the same time**, so the guide does them one after the other. If your quota allows other families (for example `Standard_D4s_v3` / `Standard_D2s_v3`), you can pass those sizes with `--vm-size` / `--instance-type`.

### B4. Download the workspace config
Studio → click your workspace name (top right) → **Download config file**, or Portal → workspace → **Overview → Download config.json**. Save it as `config.json` in the **repo root**. It is already in `.gitignore`.

---

## Part C: Set up the machine you will submit from

Pick one option.

**Option 1: your laptop (Windows, macOS or Linux)**
1. Install Python 3.10–3.12 and Git.
2. Install the **Azure CLI** (https://learn.microsoft.com/cli/azure/install-azure-cli), then run:
   ```bash
   az login                      # browser opens; sign in with the same account
   az account show               # check it shows your free-trial subscription
   ```
3. Set up the repo:
   ```bash
   git clone https://github.com/<you>/fm-demand-forecasting.git
   cd fm-demand-forecasting
   python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -e ".[dev,azure]"
   # copy config.json (Part B4) into this folder
   ```

**Option 2: Azure Cloud Shell (nothing to install)**
Portal → **Cloud Shell** icon (top bar) → **Bash**. When asked about storage, choose *No storage account required*. Files are temporary, which is fine here.
```bash
git clone https://github.com/<you>/fm-demand-forecasting.git && cd fm-demand-forecasting
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[azure]"
# upload config.json with "Manage files → Upload" (it lands in ~), then:
mv ~/config.json .
```
You are already logged in inside Cloud Shell.

---

## Part D: Prepare data and test locally (5 minutes, CPU, no Azure cost)

```bash
pytest -q                                                    # 9 tests pass
python scripts/make_synthetic.py --out data/synthetic_ft --n-existing 600
python scripts/run_pipeline_local.py --data data/synthetic_ft --model covariate_regression --out results/pipeline_baseline
```
`--n-existing 600` creates about 220 complete past launches for fine-tuning. The default 240 gives too few launch episodes.

Optional: if your laptop has 8 GB or more of RAM, try the real fine-tuning locally first (about 10–30 minutes on a laptop CPU):
```bash
pip install -e ".[chronos]"
python scripts/run_pipeline_local.py --data data/synthetic_ft --model chronos2 --num-steps 300
```

---

## Part E: Run the pipeline in Azure ML

### E1. Smoke run with the CPU baseline
This checks the compute, environment, data upload and pipeline wiring cheaply. The **first run builds the Docker image, which takes about 15–25 minutes**. Later runs reuse it.
```bash
python azureml/run_pipeline.py --data data/synthetic_ft --model covariate_regression
```
What happens:
1. The compute cluster `cpu-cluster` is created (0 nodes, so no cost yet).
2. Environment `fmforecast-env` is registered and its image is built from `azureml/environment/conda.yaml` (CPU PyTorch, chronos-forecasting, mlflow and so on).
3. `data/synthetic_ft` is uploaded as the Data asset `demand-synthetic`.
4. The pipeline is submitted. The terminal prints a **Studio link** and streams logs.

### E2. The real run: fine-tune Chronos-2
```bash
python azureml/run_pipeline.py --data data/synthetic_ft --model chronos2 --num-steps 300
```
Options:
- `--base-model amazon/chronos-2` uses the 120M model. It is slower on CPU; better with a GPU after you upgrade.
- `--finetune-mode lora` uses LoRA adapters instead of full fine-tuning.
- `--learning-rate 1e-5`, `--num-steps 300` control the training.

### E3. Follow it in Azure ML studio
- **Jobs → fm-demand-forecasting →** latest run shows the pipeline graph with 3 steps.
- Click a step:
  - **Outputs + logs → user_logs/std_log.txt** has the printed progress.
  - **Metrics** has the MLflow metrics, for example `nl_WAPE_n4_fine_tuned` vs `nl_WAPE_n4_zero_shot` and `existing_WAPE_covariates`.
  - **Outputs → evaluation** has `metrics_new_launch.csv`, `metrics_existing.csv` and `decision.json`.
- **Compute → Compute clusters → cpu-cluster** shows the node count go 0 → 1 → 0.

### E4. Model registration
When the run finishes, `run_pipeline.py` downloads `decision.json`.
- If the fine-tuned model's mean weighted quantile loss (WQL) on 1–8 weeks of history is **≤ the zero-shot model's**, the bundle is registered as **Models → `fm-demand-forecaster`**. Its tags record the job and the scores.
- If not, it is not registered. Try more steps, a different learning rate, LoRA, or more launch history.

The model bundle contains:
```
config.json  launch_prior.pkl  chronos2_base/  chronos2_launch_ft/  finetune_report.json
```

---

## Part F: Deploy as a real-time endpoint

1. **Free the quota.** Wait until `cpu-cluster` shows **0 nodes**, about 2 minutes after the last job. Stop any running compute instance.
2. **Build a test request** with 3 existing products and 2 products not yet launched:
   ```bash
   python azureml/deploy/make_sample_request.py --data data/synthetic_ft
   ```
3. **Deploy.** The endpoint name must be unique in the region, so add your initials or digits:
   ```bash
   python azureml/deploy_online.py --endpoint fmforecast-ab12
   ```
   This takes 10–20 minutes. It creates the endpoint and the `blue` deployment on `Standard_DS2_v2` (1 instance), with `score.py` plus a copy of the `fmforecast` package. It routes 100% of traffic to `blue`, then calls the endpoint with the sample request and prints the first forecast rows.
4. **Test in Studio:** **Endpoints → fmforecast-ab12 → Test**. Paste the contents of `azureml/deploy/sample_request.json` and click **Test**.
5. **Call it from any app:** **Endpoints → fmforecast-ab12 → Consume** shows the REST URL and the key.
   ```bash
   curl -X POST "https://fmforecast-ab12.<region>.inference.ml.azure.com/score" \
        -H "Authorization: Bearer <KEY>" -H "Content-Type: application/json" \
        -d @azureml/deploy/sample_request.json
   ```
   Request body:
   ```json
   {"sales": [{"item_id": "...", "timestamp": "YYYY-MM-DD", "target": 0, "price": 0, "promo": 0, "holiday": 0}],
    "products": [{"item_id": "...", "launch_date": "YYYY-MM-DD", "category": "...", "brand": "...", "brand_tier": "...",
                  "pack_size": "...", "is_line_extension": 0, "list_price": 0}],
    "future_plan": [{"item_id": "...", "timestamp": "YYYY-MM-DD", "price": 0, "promo": 0, "holiday": 0}]}
   ```
   - Products with **26 or more weeks** of sales are forecast by the zero-shot Chronos-2 with covariates.
   - Products with **fewer weeks, or none**, go through the analog prior plus the **fine-tuned** Chronos-2.
   - Response: `{"forecast": [{"item_id", "timestamp", "mean", "q0.1", "q0.5", "q0.9", "module", "n_history"}]}`.
6. **Logs:** **Endpoints → fmforecast-ab12 → Logs** shows any error raised in `score.py`.

---

## Part G: Automate retraining (optional)
```bash
python azureml/schedule_pipeline.py                 # 1st of every month, 02:00 India Standard Time
python azureml/schedule_pipeline.py --cron "0 3 * * 1"   # or: every Monday 03:00
python azureml/schedule_pipeline.py --disable
```
To retrain on new data, upload a new version of the data asset:
```bash
python azureml/run_pipeline.py --data <new_folder> --no-wait
```
Scheduled runs appear under **Jobs → fm-demand-forecasting-scheduled**. Check `decision.json`, then register the new bundle from the run outputs and update the deployment:
```bash
python azureml/deploy_online.py --endpoint fmforecast-ab12
```
This redeploys `blue` with the latest model version.

---

## Part H: Costs and cleanup
- **The online endpoint bills every hour it exists**, even when idle. Delete it when you finish testing:
  ```bash
  python azureml/cleanup.py --endpoint fmforecast-ab12
  ```
- The compute cluster at **0 nodes** has no compute cost.
- Storage, the container registry and Key vault have small monthly costs.
- To delete **everything**: Portal → **Resource groups → rg-fmforecast → Delete resource group**.
- Check spending in Portal → **Cost Management + Billing**.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `QuotaExceeded` / *not enough quota* when creating the cluster or the deployment | Check Part B3. Wait for the cluster to reach 0 nodes, stop compute instances, or use a smaller VM (`--vm-size Standard_DS2_v2` for training). Free subscriptions can't get increases; upgrade to pay-as-you-go, then request quota in Studio. |
| VM size *not available in this region* | Pick a size listed in Studio → Compute → New → VM sizes for your region, and pass it with `--vm-size` / `--instance-type`. |
| Environment build fails | Studio → Environments → fmforecast-env → **Build log**. Usually a pip resolution error; pin versions in `conda.yaml`. |
| Fine-tune step: *only N complete launch episodes* | Generate more history: `make_synthetic.py --n-existing 600` (or more). On real data you need at least 20 launches with 40 or more weeks of sales before the evaluation cutoff. |
| Fine-tune step out of memory | Lower `--batch-size` (16) or use `chronos-2-small`. |
| Deployment fails / *ResourceNotReady* | Endpoint → Logs. Usually an import error or memory. `Standard_DS2_v2` has 7 GB, which is enough for chronos-2-small. A bigger VM needs more quota. |
| Endpoint returns `{"error": ...}` | The message comes from `score.py`. Check that column names match the request schema above. |
| Endpoint name already exists | Endpoint names are unique per region; choose another. |
| Request timeout | Send fewer items per call (each call forecasts every item in the request), or raise `request_timeout_ms` in `deploy_online.py`. |

### After upgrading (GPU)
1. In `azureml/environment/conda.yaml`, remove the `--extra-index-url .../cpu` line.
2. In `azureml/common.py`, set `BASE_IMAGE = "mcr.microsoft.com/azureml/openmpi5.0-cuda12.6-ubuntu24.04:latest"` (or a current CUDA base image).
3. Request quota for a GPU family, for example **NCasT4_v3**.
4. Run `python azureml/run_pipeline.py --vm-size Standard_NC4as_T4_v3 --compute gpu-cluster --base-model amazon/chronos-2`.
