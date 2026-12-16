"""Azure ML step 1: fine-tune Chronos-2 on launch episodes and write the model bundle."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from fmforecast.newlaunch.finetune import FinetuneConfig  # noqa: E402
from fmforecast.pipeline_steps import step_finetune  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="chronos2")
ap.add_argument("--base-model", default="autogluon/chronos-2-small")
ap.add_argument("--finetune-mode", default="full")
ap.add_argument("--num-steps", type=int, default=300)
ap.add_argument("--learning-rate", type=float, default=1e-5)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--horizon", type=int, default=13)
a = ap.parse_args()

cfg = FinetuneConfig(base_model=a.base_model, finetune_mode=a.finetune_mode, num_steps=a.num_steps,
                     learning_rate=a.learning_rate, batch_size=a.batch_size, prediction_length=a.horizon)
step_finetune(a.data, a.out, a.model, cfg, horizon=a.horizon)
