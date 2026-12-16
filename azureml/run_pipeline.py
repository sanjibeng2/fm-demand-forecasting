"""Submit the end-to-end pipeline to Azure ML and register the model if it passes evaluation.

    python azureml/run_pipeline.py --data data/synthetic_ft
    python azureml/run_pipeline.py --data data/synthetic_ft --model covariate_regression   # quick smoke test

Steps performed:
  1. connect to the workspace (config.json)
  2. create/get the CPU compute cluster (scales to 0 when idle)
  3. register the environment (first build takes ~10-20 min, then cached)
  4. upload the dataset as a Data asset
  5. submit the pipeline: fine-tune -> evaluate -> forecast, stream the logs
  6. download the evaluation; if decision.json says promote -> register the model bundle
"""
import argparse
import json
from pathlib import Path

from azure.ai.ml import Input
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Data, Model

from common import DATA_NAME, MODEL_NAME, build_pipeline, ensure_compute, ensure_environment, get_ml_client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic_ft", help="local folder with sales.csv, products.csv, future_plan.csv")
    ap.add_argument("--compute", default="cpu-cluster")
    ap.add_argument("--vm-size", default="Standard_DS3_v2")
    ap.add_argument("--model", default="chronos2", help="chronos2 | covariate_regression")
    ap.add_argument("--base-model", default="autogluon/chronos-2-small")
    ap.add_argument("--num-steps", type=int, default=300)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--finetune-mode", default="full")
    ap.add_argument("--experiment", default="fm-demand-forecasting")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args()

    ml = get_ml_client()
    print(f"workspace: {ml.workspace_name}")
    ensure_compute(ml, a.compute, a.vm_size)
    env = ensure_environment(ml)
    print(f"environment: {env}")

    data_asset = ml.data.create_or_update(Data(name=DATA_NAME, path=a.data, type=AssetTypes.URI_FOLDER,
                                               description="sales.csv, products.csv, future_plan.csv"))
    print(f"data asset: {data_asset.name}:{data_asset.version}")

    pipeline_fn = build_pipeline(env, a.compute)
    job = pipeline_fn(data=Input(type=AssetTypes.URI_FOLDER, path=data_asset.id), model=a.model,
                      base_model=a.base_model, num_steps=a.num_steps, learning_rate=a.learning_rate,
                      finetune_mode=a.finetune_mode)
    job = ml.jobs.create_or_update(job, experiment_name=a.experiment)
    print(f"submitted: {job.name}\nstudio: {job.studio_url}")
    if a.no_wait:
        return
    ml.jobs.stream(job.name)

    dl = Path("results/azure") / job.name
    ml.jobs.download(name=job.name, output_name="evaluation", download_path=str(dl))
    decision_file = next(dl.rglob("decision.json"))
    decision = json.loads(decision_file.read_text())
    print(json.dumps(decision, indent=2))

    if decision.get("promote"):
        model = Model(
            name=MODEL_NAME, type=AssetTypes.CUSTOM_MODEL,
            path=f"azureml://jobs/{job.name}/outputs/model_bundle",
            description="Chronos-2 (base + launch fine-tuned) + attribute/analog launch prior",
            tags={"pipeline_job": job.name, "base_model": a.base_model,
                  "nl_WQL": json.dumps(decision.get("new_launch_mean_WQL_n>=1", {}))},
        )
        model = ml.models.create_or_update(model)
        print(f"registered model {model.name}:{model.version}")
    else:
        print("fine-tuned model did NOT beat zero-shot -> not registered (see evaluation outputs)")


if __name__ == "__main__":
    main()
