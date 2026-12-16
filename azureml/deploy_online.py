"""Deploy the registered model bundle to a managed online endpoint (real-time REST API) and test it.

    python azureml/deploy_online.py --endpoint fmforecast-<your-initials>
    python azureml/deploy_online.py --endpoint fmforecast-ab --test-only     # just invoke again

Quota note (free trial): a managed deployment reserves ceil(1.2 x instances) x vCPUs of the VM size,
so 1 x Standard_DS2_v2 (2 vCPU) needs 4 vCPUs of quota. Make sure the training cluster has
scaled down to 0 nodes and any compute instance is stopped before deploying.
"""
import argparse
import json
import shutil
from pathlib import Path

from azure.ai.ml.entities import (CodeConfiguration, ManagedOnlineDeployment, ManagedOnlineEndpoint,
                                  OnlineRequestSettings)

from common import ENV_NAME, MODEL_NAME, REPO_ROOT, get_ml_client


def build_code_dir() -> Path:
    """score.py + a copy of the fmforecast package = the code uploaded with the deployment."""
    build = REPO_ROOT / "build" / "endpoint_code"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "azureml" / "deploy" / "score.py", build / "score.py")
    shutil.copytree(REPO_ROOT / "src" / "fmforecast", build / "fmforecast",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True, help="globally unique within the region, e.g. fmforecast-ab12")
    ap.add_argument("--deployment", default="blue")
    ap.add_argument("--instance-type", default="Standard_DS2_v2")
    ap.add_argument("--model-version", default=None, help="default: latest registered version")
    ap.add_argument("--request", default="azureml/deploy/sample_request.json")
    ap.add_argument("--test-only", action="store_true")
    a = ap.parse_args()
    ml = get_ml_client()

    if not a.test_only:
        ep = ManagedOnlineEndpoint(name=a.endpoint, auth_mode="key",
                                   description="Demand forecasting: existing + new launch products")
        print("creating endpoint ...")
        ml.online_endpoints.begin_create_or_update(ep).result()

        model = (ml.models.get(MODEL_NAME, version=a.model_version) if a.model_version
                 else ml.models.get(MODEL_NAME, label="latest"))
        env = ml.environments.get(ENV_NAME, label="latest")
        dep = ManagedOnlineDeployment(
            name=a.deployment, endpoint_name=a.endpoint, model=model, environment=env,
            code_configuration=CodeConfiguration(code=str(build_code_dir()), scoring_script="score.py"),
            instance_type=a.instance_type, instance_count=1,
            request_settings=OnlineRequestSettings(request_timeout_ms=90000, max_concurrent_requests_per_instance=1),
        )
        print(f"creating deployment {a.deployment} with {model.name}:{model.version} on {a.instance_type} "
              "(10-20 min) ...")
        ml.online_deployments.begin_create_or_update(dep).result()
        ep = ml.online_endpoints.get(a.endpoint)
        ep.traffic = {a.deployment: 100}
        ml.online_endpoints.begin_create_or_update(ep).result()

    resp = ml.online_endpoints.invoke(endpoint_name=a.endpoint, request_file=a.request, deployment_name=a.deployment)
    out = json.loads(resp)
    if isinstance(out, str):
        out = json.loads(out)
    if "error" in out:
        print("ERROR from endpoint:", out["error"])
    else:
        rows = out["forecast"]
        print(f"{len(rows)} forecast rows; first 5:")
        for r in rows[:5]:
            print(r)
    ep = ml.online_endpoints.get(a.endpoint)
    print(f"\nscoring URI: {ep.scoring_uri}\nget the key: Studio -> Endpoints -> {a.endpoint} -> Consume")


if __name__ == "__main__":
    main()
