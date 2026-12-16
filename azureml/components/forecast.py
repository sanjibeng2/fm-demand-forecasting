"""Azure ML step 3: batch forecast of the plan horizon with the model bundle (same code as the endpoint)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from fmforecast.pipeline_steps import step_forecast  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model-bundle", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
step_forecast(a.data, a.model_bundle, a.out)
