"""Stop spending: delete the online endpoint (billed per hour while it exists), disable the schedule,
optionally delete the compute cluster.  The cluster itself costs nothing at 0 nodes.

    python azureml/cleanup.py --endpoint fmforecast-ab12 [--delete-cluster]

To remove EVERYTHING (workspace, storage, registry, key vault): delete the resource group in the
Azure portal (Resource groups -> rg-fmforecast -> Delete resource group).
"""
import argparse

from common import get_ml_client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--schedule", default="fm-monthly-retrain")
    ap.add_argument("--compute", default="cpu-cluster")
    ap.add_argument("--delete-cluster", action="store_true")
    a = ap.parse_args()
    ml = get_ml_client()
    if a.endpoint:
        print(f"deleting endpoint {a.endpoint} ...")
        ml.online_endpoints.begin_delete(name=a.endpoint).result()
    try:
        ml.schedules.begin_disable(name=a.schedule).result()
        print(f"schedule {a.schedule} disabled")
    except Exception:
        pass
    if a.delete_cluster:
        ml.compute.begin_delete(a.compute).result()
        print(f"compute {a.compute} deleted")


if __name__ == "__main__":
    main()
