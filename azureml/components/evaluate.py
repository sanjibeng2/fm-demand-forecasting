"""Azure ML step 2: backtests (zero-shot vs fine-tuned, existing products) + promotion decision."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from fmforecast.pipeline_steps import step_evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model-bundle", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
step_evaluate(a.data, a.model_bundle, a.out)
