"""Retrain + re-forecast automatically: run the pipeline on a schedule (default: 1st of every month, 02:00 IST).

    python azureml/schedule_pipeline.py                 # create / update the schedule
    python azureml/schedule_pipeline.py --disable       # pause it

The scheduled run uses the latest version of the data asset; upload fresh data with
`python azureml/run_pipeline.py --data <folder> --no-wait` or by creating a new data-asset version.
Note: a scheduled run does not auto-register the model; register it from the run outputs in Studio
(Jobs -> run -> model_bundle output -> Register) after checking evaluation/decision.json.
"""
import argparse

from azure.ai.ml import Input
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import CronTrigger, JobSchedule

from common import DATA_NAME, build_pipeline, ensure_environment, get_ml_client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fm-monthly-retrain")
    ap.add_argument("--compute", default="cpu-cluster")
    ap.add_argument("--cron", default="0 2 1 * *", help="minute hour day-of-month month day-of-week")
    ap.add_argument("--time-zone", default="India Standard Time")
    ap.add_argument("--disable", action="store_true")
    a = ap.parse_args()
    ml = get_ml_client()

    if a.disable:
        ml.schedules.begin_disable(name=a.name).result()
        print(f"schedule {a.name} disabled")
        return

    env = ensure_environment(ml)
    data = ml.data.get(DATA_NAME, label="latest")
    job = build_pipeline(env, a.compute)(data=Input(type=AssetTypes.URI_FOLDER, path=data.id))
    job.experiment_name = "fm-demand-forecasting-scheduled"
    trigger = CronTrigger(expression=a.cron, time_zone=a.time_zone)
    sched = ml.schedules.begin_create_or_update(JobSchedule(name=a.name, trigger=trigger, create_job=job)).result()
    print(f"schedule {sched.name} active: {sched.is_enabled}")


if __name__ == "__main__":
    main()
