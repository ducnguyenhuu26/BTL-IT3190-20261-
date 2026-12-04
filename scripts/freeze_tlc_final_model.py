"""Freeze or verify the selected Green Taxi forecasting model and weights."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

from scripts.run_tlc_green_forecast import FEATURES, PANEL, PROCESSED, ROOT, sha256

SELECTION = ROOT / "results/tlc_architecture_selection/selection.json"
SOURCE_MODEL = ROOT / "results/tlc_architecture_selection/selected_refit_through_2024.txt"
FINAL_MODEL = ROOT / "results/tlc_final_model/lightgbm_2023_2024.txt"
LOCK = ROOT / "configs/tlc_green_final_model_lock.json"
CODE = {
    "selection": ROOT / "scripts/select_tlc_architecture.py",
    "online_correction": ROOT / "scripts/compare_tlc_models.py",
    "features": ROOT / "src/tlc_green_data.py",
}


def training_digest() -> tuple[int, str]:
    panel = pd.read_csv(PANEL, parse_dates=["date"])
    train = panel[panel.date < "2025-01-01"]
    if len(train) != 8772 or train.date.min() != pd.Timestamp("2023-01-01") or train.date.max() != pd.Timestamp("2024-12-31"):
        raise ValueError("Unexpected 2023-2024 training panel")
    canonical = train.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8")
    return len(train), hashlib.sha256(canonical).hexdigest()


def freeze() -> None:
    if LOCK.exists():
        raise FileExistsError(f"Final model is already frozen: {LOCK}; use --verify")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    expected = {"base": {"n_estimators": 300, "num_leaves": 15, "min_child_samples": 15},
                "correction": "ewma_0.02", "weight_corrected": 0.75}
    if any(selection.get(key) != value for key, value in expected.items()):
        raise ValueError("Selected architecture differs from the reviewed candidate")
    if sha256(SOURCE_MODEL) != selection["refit_through_2024_model_sha256"]:
        raise ValueError("Selected model hash mismatch")
    quality = json.loads((PROCESSED / "quality_audit.json").read_text(encoding="utf-8"))
    if sha256(PANEL) != selection["panel_sha256"] or sha256(PANEL) != quality["panel_sha256"]:
        raise ValueError("Training source panel hash mismatch")
    train_rows, train_sha256 = training_digest()
    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    if FINAL_MODEL.exists():
        if sha256(FINAL_MODEL) != sha256(SOURCE_MODEL):
            raise ValueError("Existing final model differs; refusing overwrite")
    else:
        shutil.copyfile(SOURCE_MODEL, FINAL_MODEL)
    lock = {
        "status": "frozen", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "NYC Green Taxi completed pickups per zone and next date",
        "model_path": str(FINAL_MODEL.relative_to(ROOT)).replace("\\", "/"),
        "model_sha256": sha256(FINAL_MODEL),
        "fit_period": ["2023-01-01", "2024-12-31"], "train_rows": train_rows,
        "training_panel_sha256": train_sha256, "source_panel_sha256": sha256(PANEL),
        "zones_selected_from_2023": quality["top_zones_selected_from_2023"],
        "features": list(FEATURES),
        "lightgbm": {**expected["base"], "learning_rate": 0.04,
                     "objective": "regression_on_log1p_pickups", "random_state": 42},
        "online_correction": {"type": "per_zone_ewma_of_log_residual", "alpha": 0.02,
                              "initial_state": 0.0, "state_start_date": "2025-01-01",
                              "update": "after_all_zone_forecasts_for_date"},
        "blend": {"scale": "log1p", "corrected_weight": 0.75,
                  "seasonal_lag7_weight": 0.25},
        "selection_periods": {"base": "2024-Q1", "correction_and_blend": "2024-Q2"},
        "source_code_sha256": {key: sha256(path) for key, path in CODE.items()},
        "research_note": "Retrospective design; 2025 and 2026 results had been seen before the new architecture study.",
    }
    with LOCK.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    verify()


def verify() -> None:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    model = ROOT / lock["model_path"]
    if sha256(model) != lock["model_sha256"]:
        raise ValueError("Frozen model hash mismatch")
    rows, digest = training_digest()
    if rows != lock["train_rows"] or digest != lock["training_panel_sha256"]:
        raise ValueError("Training rows or hash changed")
    if sha256(PANEL) != lock["source_panel_sha256"]:
        print("Compressed panel bytes differ; canonical 2023-2024 training rows match")
    for key, path in CODE.items():
        if sha256(path) != lock["source_code_sha256"][key]:
            raise ValueError(f"Frozen code hash mismatch: {key}")
    print(f"Verified frozen model: {model}")
    print(f"SHA-256: {lock['model_sha256']}")
    print("EWMA alpha=0.02; corrected weight=0.75; lag7 weight=0.25")


def restore() -> None:
    """Recreate the ignored model file from a matching selection artifact."""
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if sha256(SOURCE_MODEL) != lock["model_sha256"]:
        raise ValueError("Rebuilt selection model differs from the frozen model")
    destination = ROOT / lock["model_path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copyfile(SOURCE_MODEL, destination)
    verify()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check the immutable lock and local artifact")
    mode.add_argument("--restore", action="store_true", help="Restore a matching local model without changing the lock")
    args = parser.parse_args()
    if args.verify:
        verify()
    elif args.restore:
        restore()
    else:
        freeze()


if __name__ == "__main__":
    main()
