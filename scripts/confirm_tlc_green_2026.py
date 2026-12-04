"""Confirm the frozen 2023–24 Green Taxi forecast on later 2026 records."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.collect_tlc_green import ROOT, USER_AGENT, sha256
from scripts.run_tlc_green_forecast import (LOCK, MODEL, PANEL, SOURCE_FILES,
                                            adapted_log, base_log, score)
from src.online_gaussian_bias import KalmanParams
from src.tlc_green_data import make_features

CONFIG = ROOT / "configs/tlc_green_2026_confirmation.json"
RAW = ROOT / "data/raw/tlc_green_2026/2026-10-16"
PROCESSED = ROOT / "data/processed/tlc_green_2026/2026-10-16"
OUT = ROOT / "results/tlc_green_2026_confirmation"
NEW_PANEL = PROCESSED / "daily_top_zones.csv.gz"
PROTOCOL = ROOT / "reports/TLC_2026_CONFIRMATION_PROTOCOL.md"


def months(config: dict) -> list[str]:
    return [str(m) for m in pd.period_range(config["first_month"],
                                              config["last_month"], freq="M")]


def parquet_is_complete(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            if stream.read(4) != b"PAR1":
                return False
            stream.seek(-4, 2)
            if stream.read(4) != b"PAR1":
                return False
        pq.ParquetFile(path)
        return True
    except Exception:
        return False


def download_parquet(url: str, path: Path) -> None:
    temp = path.with_suffix(".download")
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=90) as response, temp.open("wb") as target:
                expected = response.headers.get("Content-Length")
                received = 0
                while block := response.read(1 << 20):
                    target.write(block)
                    received += len(block)
            if expected is not None and received != int(expected):
                raise ValueError(f"Incomplete parquet: received {received}/{expected} bytes")
            if not parquet_is_complete(temp):
                raise ValueError("Downloaded file is not a complete Parquet file")
            temp.replace(path)
            return
        except (HTTPError, URLError, OSError, ValueError):
            temp.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def collect() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config_sha256"] != sha256(CONFIG) or [r["month"] for r in manifest["files"]] != months(config):
            raise ValueError("Existing 2026 manifest disagrees with frozen config")
        repaired = False
        for record in manifest["files"]:
            path = RAW / record["filename"]
            if path.exists() and sha256(path) == record["sha256"] and parquet_is_complete(path):
                continue
            download_parquet(record["url"], path)
            record.update({"bytes": path.stat().st_size, "sha256": sha256(path),
                           "recorded_at_utc": datetime.now(timezone.utc).isoformat()})
            repaired = True
            print(f"Repaired {record['month']}: {path.stat().st_size:,} bytes", flush=True)
        if repaired:
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Verified {len(manifest['files'])} cached 2026 files", flush=True)
        return
    records = []
    for month in months(config):
        filename = f"green_tripdata_{month}.parquet"
        path = RAW / filename
        url = config["source_template"].format(month=month)
        if not path.exists() or not parquet_is_complete(path):
            download_parquet(url, path)
            time.sleep(0.3)
        records.append({"month": month, "filename": filename, "url": url,
                        "bytes": path.stat().st_size, "sha256": sha256(path),
                        "recorded_at_utc": datetime.now(timezone.utc).isoformat()})
        print(f"{month}: {path.stat().st_size:,} bytes", flush=True)
    manifest = {"source_page": config["source_page"], "config_sha256": sha256(CONFIG),
                "user_agent": USER_AGENT, "files": records}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def prepare() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    manifest_path = RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["config_sha256"] != sha256(CONFIG) or [r["month"] for r in manifest["files"]] != months(config):
        raise ValueError("Manifest and confirmation config disagree")
    audits, chunks = [], []
    for record in manifest["files"]:
        path = RAW / record["filename"]
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Raw monthly hash mismatch: {path}")
        data = pq.read_table(path, columns=["lpep_pickup_datetime", "PULocationID"]).to_pandas()
        date = pd.to_datetime(data.lpep_pickup_datetime, errors="coerce")
        zone = pd.to_numeric(data.PULocationID, errors="coerce")
        period = pd.Period(record["month"], freq="M")
        in_month = (date >= period.start_time) & (date < (period + 1).start_time)
        valid_zone = zone.between(config["valid_zone_min"], config["valid_zone_max"]) & (zone % 1 == 0)
        valid = in_month & valid_zone
        counted = pd.DataFrame({"date": date[valid].dt.floor("D"), "zone": zone[valid].astype(int)})
        chunks.append(counted.groupby(["date", "zone"], sort=True).size().rename("pickups").reset_index())
        audits.append({"month": record["month"], "raw_rows": len(data),
                       "missing_timestamp": int(date.isna().sum()),
                       "outside_month": int((~in_month & date.notna()).sum()),
                       "invalid_zone": int((~valid_zone).sum()),
                       "kept_rows": int(valid.sum())})
        print(f"Prepared {record['month']}: kept {int(valid.sum()):,}/{len(data):,}", flush=True)
    original_quality = json.loads((ROOT / "data/processed/tlc_green/2026-10-16/quality_audit.json").read_text(encoding="utf-8"))
    zones = original_quality["top_zones_selected_from_2023"]
    if len(zones) != 12 or len(set(zones)) != 12:
        raise ValueError("Invalid frozen zone list")
    daily = pd.concat(chunks).groupby(["date", "zone"], as_index=False).pickups.sum()
    last_day = (pd.Period(config["last_month"], freq="M") + 1).start_time - pd.Timedelta(days=1)
    dates = pd.date_range(pd.Period(config["first_month"], freq="M").start_time, last_day, freq="D")
    skeleton = pd.MultiIndex.from_product([dates, zones], names=["date", "zone"]).to_frame(index=False)
    panel = skeleton.merge(daily, on=["date", "zone"], how="left", validate="one_to_one")
    panel["pickups"] = panel.pickups.fillna(0).astype(int)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(NEW_PANEL, index=False, compression="gzip")
    pd.DataFrame(audits).to_csv(PROCESSED / "monthly_quality.csv", index=False)
    quality = {"months": len(audits), "days": len(dates), "zones": zones,
               "raw_rows": int(sum(a["raw_rows"] for a in audits)),
               "kept_rows": int(sum(a["kept_rows"] for a in audits)),
               "panel_rows": len(panel), "zero_zone_days": int((panel.pickups == 0).sum()),
               "manifest_sha256": sha256(manifest_path), "panel_sha256": sha256(NEW_PANEL),
               "original_panel_sha256": sha256(PANEL)}
    (PROCESSED / "quality_audit.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(json.dumps(quality, indent=2), flush=True)


def checked_frame() -> tuple[pd.DataFrame, dict]:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    for name, path in {**SOURCE_FILES, "model": MODEL}.items():
        if sha256(path) != lock["sha256"][name]:
            raise ValueError(f"Frozen model input changed: {name}")
    quality = json.loads((PROCESSED / "quality_audit.json").read_text(encoding="utf-8"))
    if (sha256(NEW_PANEL) != quality["panel_sha256"] or
            sha256(RAW / "manifest.json") != quality["manifest_sha256"] or
            sha256(PANEL) != quality["original_panel_sha256"]):
        raise ValueError("Confirmation provenance changed")
    history = pd.read_csv(PANEL, parse_dates=["date"])
    future = pd.read_csv(NEW_PANEL, parse_dates=["date"])
    if sorted(future.zone.unique().tolist()) != sorted(quality["zones"]):
        raise ValueError("Confirmation zones differ from train selection")
    if len(future) != quality["panel_rows"] or future.date.min() != pd.Timestamp("2026-01-01") or future.date.max() != pd.Timestamp("2026-08-31"):
        raise ValueError("Unexpected confirmation range")
    frame = make_features(pd.concat([history, future], ignore_index=True))
    frame = frame.loc[frame.date >= "2026-01-01"].copy()
    frame["zone"] = pd.Categorical(frame.zone, categories=sorted(quality["zones"]))
    return frame, lock


def evaluate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    marker = OUT / "confirmation_started.json"
    if marker.exists():
        raise FileExistsError("2026 confirmation was already started")
    frame, lock = checked_frame()
    if lock["params"] is None:
        selected_params = None
    else:
        selected_params = KalmanParams(**lock["params"])
    if not (ROOT / "results/tlc_green/test_started.json").exists():
        raise ValueError("Original 2025 locked test must precede confirmation")
    marker.write_text(json.dumps({"started_at_utc": datetime.now(timezone.utc).isoformat(),
                                  "selection_lock_sha256": sha256(LOCK),
                                  "confirmation_config_sha256": sha256(CONFIG),
                                  "protocol_sha256": sha256(PROTOCOL),
                                  "new_panel_sha256": sha256(NEW_PANEL)}, indent=2), encoding="utf-8")
    model = lgb.Booster(model_file=str(MODEL))
    base = base_log(model, frame)
    selected = base.copy() if selected_params is None else adapted_log(frame, base, selected_params)
    naive = frame.lag7.to_numpy(float)
    if not np.isfinite(naive).all():
        raise ValueError("Lag7 seasonal naive must exist throughout 2026")
    metrics = {"n": len(frame), "selection_lock_sha256": sha256(LOCK),
               "seasonal_naive": score(frame, np.log1p(naive)),
               "LightGBM": score(frame, base), "LightGBM_Kalman": score(frame, selected)}
    predictions = pd.DataFrame({"date": frame.date, "zone": frame.zone.astype(int),
                                "actual": frame.pickups, "seasonal_naive": naive,
                                "LightGBM": np.expm1(base), "LightGBM_Kalman": np.expm1(selected)})
    predictions.to_csv(OUT / "predictions.csv.gz", index=False, compression="gzip")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("collect", "prepare", "evaluate"), required=True)
    stage = parser.parse_args().stage
    {"collect": collect, "prepare": prepare, "evaluate": evaluate}[stage]()


if __name__ == "__main__":
    main()
