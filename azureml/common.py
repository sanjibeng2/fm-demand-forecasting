"""Shared helpers for the Azure ML scripts: workspace connection, compute, environment, pipeline."""
from __future__ import annotations

import os
from pathlib import Path

from azure.ai.ml import Input, MLClient, Output, command, dsl
from azure.ai.ml.entities import AmlCompute, Environment
from azure.identity import DefaultAzureCredential

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_NAME = "fmforecast-env"
BASE_IMAGE = "mcr.microsoft.com/azureml/openmpi5.0-ubuntu24.04:latest"
MODEL_NAME = "fm-demand-forecaster"
DATA_NAME = "demand-synthetic"


def get_ml_client() -> MLClient:
    """Connect using ./config.json (downloaded from the workspace page) or environment variables
    AZURE_SUBSCRIPTION_ID / AZURE_RESOURCE_GROUP / AZUREML_WORKSPACE."""
    cred = DefaultAzureCredential()
    for p in (Path.cwd() / "config.json", REPO_ROOT / "config.json", REPO_ROOT / "azureml" / "config.json"):
        if p.exists():
            return MLClient.from_config(credential=cred, path=str(p))
    return MLClient(cred, os.environ["AZURE_SUBSCRIPTION_ID"], os.environ["AZURE_RESOURCE_GROUP"],
                    os.environ["AZUREML_WORKSPACE"])


def ensure_compute(ml: MLClient, name: str = "cpu-cluster", size: str = "Standard_DS3_v2", max_nodes: int = 1):
    """CPU cluster that scales to ZERO when idle (no cost while idle, frees quota for the endpoint)."""
    try:
        return ml.compute.get(name)
    except Exception:
        cluster = AmlCompute(name=name, size=size, min_instances=0, max_instances=max_nodes,
                             idle_time_before_scale_down=120, tier="Dedicated")
        print(f"creating compute cluster {name} ({size}) ...")
        return ml.compute.begin_create_or_update(cluster).result()


def ensure_environment(ml: MLClient) -> str:
    env = Environment(name=ENV_NAME, image=BASE_IMAGE,
                      conda_file=str(REPO_ROOT / "azureml" / "environment" / "conda.yaml"),
                      description="Chronos-2 (CPU torch) + fmforecast dependencies")
    env = ml.environments.create_or_update(env)
    return f"{env.name}:{env.version}"


def build_pipeline(env: str, compute: str):
    code = str(REPO_ROOT)  # uploaded minus .amlignore entries
    finetune = command(
        name="finetune_chronos2", display_name="1 - fine-tune Chronos-2 on launch episodes",
        code=code, environment=env,
        command=("python azureml/components/finetune.py --data ${{inputs.data}} --out ${{outputs.model_bundle}} "
                 "--model ${{inputs.model}} --base-model ${{inputs.base_model}} --num-steps ${{inputs.num_steps}} "
                 "--learning-rate ${{inputs.learning_rate}} --finetune-mode ${{inputs.finetune_mode}} "
                 "--horizon ${{inputs.horizon}}"),
        inputs={"data": Input(type="uri_folder"), "model": "chronos2", "base_model": "autogluon/chronos-2-small",
                "num_steps": 300, "learning_rate": 1e-5, "finetune_mode": "full", "horizon": 13},
        outputs={"model_bundle": Output(type="uri_folder")},
    )
    evaluate = command(
        name="evaluate", display_name="2 - backtest zero-shot vs fine-tuned",
        code=code, environment=env,
        command=("python azureml/components/evaluate.py --data ${{inputs.data}} "
                 "--model-bundle ${{inputs.model_bundle}} --out ${{outputs.evaluation}}"),
        inputs={"data": Input(type="uri_folder"), "model_bundle": Input(type="uri_folder")},
        outputs={"evaluation": Output(type="uri_folder")},
    )
    forecast = command(
        name="forecast", display_name="3 - batch forecast (plan horizon)",
        code=code, environment=env,
        command=("python azureml/components/forecast.py --data ${{inputs.data}} "
                 "--model-bundle ${{inputs.model_bundle}} --out ${{outputs.forecast}}"),
        inputs={"data": Input(type="uri_folder"), "model_bundle": Input(type="uri_folder")},
        outputs={"forecast": Output(type="uri_folder")},
    )

    @dsl.pipeline(name="fm-demand-forecasting", default_compute=compute,
                  description="Fine-tune Chronos-2 for new launches -> evaluate -> forecast")
    def fm_pipeline(data, model: str = "chronos2", base_model: str = "autogluon/chronos-2-small",
                    num_steps: int = 300, learning_rate: float = 1e-5, finetune_mode: str = "full",
                    horizon: int = 13):
        s1 = finetune(data=data, model=model, base_model=base_model, num_steps=num_steps,
                      learning_rate=learning_rate, finetune_mode=finetune_mode, horizon=horizon)
        s2 = evaluate(data=data, model_bundle=s1.outputs.model_bundle)
        s3 = forecast(data=data, model_bundle=s1.outputs.model_bundle)
        return {"model_bundle": s1.outputs.model_bundle, "evaluation": s2.outputs.evaluation,
                "forecast": s3.outputs.forecast}

    return fm_pipeline
