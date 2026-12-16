"""Run the full pipeline locally: fine-tune -> evaluate -> forecast.
This is exactly what the Azure ML pipeline runs, step by step.

  # CPU smoke test, no torch needed (baseline model, no fine-tuning)
  python scripts/run_pipeline_local.py --data data/synthetic --model covariate_regression

  # real thing: fine-tune Chronos-2-small on launch episodes (CPU ok, GPU faster)
  python scripts/make_synthetic.py --out data/synthetic_ft --n-existing 600
  python scripts/run_pipeline_local.py --data data/synthetic_ft --model chronos2 --num-steps 300
"""
import argparse

from fmforecast.newlaunch.finetune import FinetuneConfig
from fmforecast.pipeline_steps import step_evaluate, step_finetune, step_forecast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--model", default="chronos2", help="chronos2 | covariate_regression (CPU baseline)")
    ap.add_argument("--base-model", default="autogluon/chronos-2-small")
    ap.add_argument("--finetune-mode", default="full", choices=["full", "lora"])
    ap.add_argument("--num-steps", type=int, default=300)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--out", default="results/pipeline")
    a = ap.parse_args()

    ft = FinetuneConfig(base_model=a.base_model, finetune_mode=a.finetune_mode, num_steps=a.num_steps,
                        learning_rate=a.learning_rate, batch_size=a.batch_size, prediction_length=a.horizon)
    bundle = step_finetune(a.data, f"{a.out}/model_bundle", a.model, ft, horizon=a.horizon)
    step_evaluate(a.data, bundle, f"{a.out}/evaluation")
    step_forecast(a.data, bundle, f"{a.out}/forecast")


if __name__ == "__main__":
    main()
