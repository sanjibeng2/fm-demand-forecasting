"""Scoring script for the Azure ML managed online endpoint.

Request body (JSON):
{
  "sales":       [{"item_id": "SKU_0001", "timestamp": "2025-09-07", "target": 120, "price": 2.5, "promo": 0, "holiday": 0}, ...],
  "products":    [{"item_id": "NEW_001", "launch_date": "2026-01-04", "category": "snacks", "brand": "brand_B", ...}, ...],
  "future_plan": [{"item_id": "SKU_0001", "timestamp": "2025-12-28", "price": 2.5, "promo": 1, "holiday": 1}, ...]
}
Items with >= min_history weeks of sales -> existing-product model (zero-shot Chronos-2 + covariates).
Items with fewer (incl. zero)            -> new-launch model (analog prior + fine-tuned Chronos-2).
Response: {"forecast": [{"item_id", "timestamp", "mean", "q0.1", "q0.5", "q0.9", "module", "n_history"}, ...]}
"""
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # fmforecast package is copied next to this file

from fmforecast.serving import ForecastService  # noqa: E402

service = None


def init():
    global service
    model_dir = os.environ.get("AZUREML_MODEL_DIR", ".")
    service = ForecastService.load(model_dir, device="cpu")
    logging.info("fmforecast service loaded from %s: %s", model_dir, service.config.get("base_model"))


def run(raw_data):
    try:
        payload = json.loads(raw_data) if isinstance(raw_data, (str, bytes)) else raw_data
        return service.predict_json(payload)
    except Exception as e:  # return the error to the caller instead of a bare 500
        logging.exception("scoring failed")
        return {"error": f"{type(e).__name__}: {e}"}
