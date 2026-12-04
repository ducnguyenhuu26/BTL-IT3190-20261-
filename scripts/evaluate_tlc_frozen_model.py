"""Replay the frozen Green Taxi model and online state on known later months."""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.compare_tlc_models import simple_corrected
from scripts.freeze_tlc_final_model import LOCK, verify
from scripts.run_tlc_green_forecast import PANEL, ROOT, base_log, score, sha256
from src.tlc_green_data import make_features

LATER = ROOT / "data/processed/tlc_green_incremental/2026-09/daily_2026_through_september.csv.gz"
LATER_QUALITY = LATER.parent / "quality_audit.json"
OUT = ROOT / "results/tlc_final_model"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify()
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    later_quality = json.loads(LATER_QUALITY.read_text(encoding="utf-8"))
    if sha256(LATER) != later_quality["combined_panel_sha256"]:
        raise ValueError("Later panel hash mismatch")
    history = pd.read_csv(PANEL, parse_dates=["date"])
    later = pd.read_csv(LATER, parse_dates=["date"])
    frame = make_features(pd.concat([history, later], ignore_index=True))
    frame = frame[frame.date >= lock["online_correction"]["state_start_date"]].copy()
    frame["zone"] = pd.Categorical(frame.zone, categories=sorted(lock["zones_selected_from_2023"]))
    booster = lgb.Booster(model_file=str(ROOT / lock["model_path"]))
    base = base_log(booster, frame)
    alpha = float(lock["online_correction"]["alpha"])
    corrected = simple_corrected(frame, base, "ewma", alpha)
    lag7 = np.log1p(frame.lag7.to_numpy(float))
    if not np.isfinite(lag7).all():
        raise ValueError("Missing lag 7 for a replayed date")
    weight = float(lock["blend"]["corrected_weight"])
    prediction_log = weight * corrected + float(lock["blend"]["seasonal_lag7_weight"]) * lag7
    periods = {
        "2025": ("2025-01-01", "2026-01-01"),
        "2026-01_to_08": ("2026-01-01", "2026-09-01"),
        "2026-09": ("2026-09-01", "2026-10-01"),
    }
    metrics = {}
    for name, (start, stop) in periods.items():
        mask = ((frame.date >= start) & (frame.date < stop)).to_numpy()
        metrics[name] = score(frame.iloc[np.flatnonzero(mask)], prediction_log[mask])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frozen_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    predictions = pd.DataFrame({"date": frame.date, "zone": frame.zone.astype(int),
                                "actual": frame.pickups, "prediction": np.expm1(prediction_log)})
    predictions.to_csv(OUT / "frozen_predictions.csv.gz", index=False,
                       compression={"method": "gzip", "mtime": 0})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
